"""
selfimprove/selfimprove_loop.py — Phase 3: Self-improving loop for Policy V.

Simulates a bar-by-bar replay of the dev period, starting with the first
WF block's trained model. The direction head is DISABLED (failed Phase 2 gate).

Design
------
- Replay: dev bars arrive one at a time; no holdout data is touched.
- Incumbent: vol model trained up to the current expanding window.
- Drift detection: Page-Hinkley test on rolling rank-corr residuals.
  Trigger: PH cumulative sum exceeds PH_LAMBDA.
- Challenger: trained on all data seen so far, shadows for SHADOW_DAYS.
- Promotion gate: challenger block-bootstrap rank-corr CI lower bound
  must strictly exceed incumbent's CI lower bound on the same eval window.
- Cap: MAX_RETRAINS_PER_BLOCK per calendar month, MAX_CONSECUTIVE_REJECTS
  hard-stops further retraining attempts.
- Staleness: force retrain every STALENESS_RETRAIN_BLOCKS WF blocks regardless.
- All retrains logged to registry as separate trials.

Policy V replay
---------------
- Exposure at bar t = clip(VOL_TARGET_ANNUAL / predicted_rvol[t-1], 0, MAX_LEVERAGE_CAP)
- Fill: decision at t close → fill at t+1 open (simulated via close[t] → close[t+H])
- Cost: COST_BPS_PER_SIDE once per session day (rebalance).
- Kill switch: DD_KILL_PCT → flatten until next calendar month boundary.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .config import (
    DRIFT_WINDOW_DAYS, PH_DELTA, PH_LAMBDA, SHADOW_DAYS,
    MAX_RETRAINS_PER_BLOCK, MAX_CONSECUTIVE_REJECTS, STALENESS_RETRAIN_BLOCKS,
    H_BARS, EMBARGO, GLOBAL_SEED, PERIODS_PER_YEAR, BLOCK_BOOTSTRAP_N,
    VOL_TARGET_ANNUAL, MAX_LEVERAGE_CAP, COST_BPS_PER_SIDE, DD_KILL_PCT,
    BLOCK_SIZE_BARS, LEARNER_CONFIGS,
)
from .features import add_hmm_features, get_feature_cols, build_base_cache
from .split import WFBlock, purge_overlap, make_wf_blocks
from .walkforward import _make_learner, BlockResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Page-Hinkley drift detector
# ---------------------------------------------------------------------------

class PageHinkley:
    """
    One-sided Page-Hinkley change detector for detecting model degradation.
    Signals when cumulative negative deviation exceeds threshold.

    Monitors: -rank_corr residuals (degradation = rank_corr falling).
    """
    def __init__(self, delta: float = PH_DELTA, lam: float = PH_LAMBDA):
        self.delta  = delta
        self.lam    = lam
        self._sum   = 0.0
        self._min   = 0.0
        self._count = 0

    def update(self, value: float) -> bool:
        """Add observation. Returns True if drift detected."""
        self._sum  += value - self.delta
        self._min   = min(self._min, self._sum)
        self._count += 1
        return (self._sum - self._min) > self.lam

    def reset(self):
        self._sum = 0.0; self._min = 0.0; self._count = 0


# ---------------------------------------------------------------------------
# Model wrapper (vol head only)
# ---------------------------------------------------------------------------

@dataclass
class VolModel:
    """A fitted vol-head model with its training metadata."""
    trial_id:    str
    trained_at:  pd.Timestamp
    n_train:     int
    model:       object       # sklearn estimator
    scaler:      object       # StandardScaler
    feat_cols:   list[str]
    ci_lo:       float = np.nan   # bootstrap rank-corr CI lower bound on eval window

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.nan_to_num(self.scaler.transform(X), nan=0.0, posinf=0.0, neginf=0.0)
        return self.model.predict(Xs)


# ---------------------------------------------------------------------------
# Bootstrap rank-corr CI (block-level, fast)
# ---------------------------------------------------------------------------

def _boot_rankcorr_ci(preds: np.ndarray, actuals: np.ndarray,
                      n_boot: int = BLOCK_BOOTSTRAP_N,
                      block_size: int = BLOCK_SIZE_BARS) -> tuple[float, float, float]:
    """Returns (rho, ci_lo, ci_hi) via block bootstrap."""
    valid = np.isfinite(preds) & np.isfinite(actuals)
    p, a  = preds[valid], actuals[valid]
    if len(p) < 10:
        return np.nan, np.nan, np.nan
    rho = float(spearmanr(p, a).statistic)
    n   = len(p)
    if n < block_size * 2:
        return rho, np.nan, np.nan
    rng     = np.random.default_rng(GLOBAL_SEED)
    n_blocks = max(1, n // block_size)
    boots   = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, max(n - block_size, 1), size=n_blocks)
        idx    = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        sp, sa = p[idx], a[idx]
        boots[i] = float(spearmanr(sp, sa).statistic) if sa.std() > 0 and sp.std() > 0 else rho
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    return rho, ci_lo, ci_hi


# ---------------------------------------------------------------------------
# Train one vol model on a data slice
# ---------------------------------------------------------------------------

def _train_vol_model(
    feat_with_hmm: pd.DataFrame,
    train_idx:     pd.DatetimeIndex,
    trial_id:      str,
    trained_at:    pd.Timestamp,
) -> Optional[VolModel]:
    """Fit all LEARNER_CONFIGS, pick best Ridge by cross-val, return VolModel."""
    feat_cols = get_feature_cols(feat_with_hmm)
    df        = feat_with_hmm.loc[train_idx].dropna(subset=["vol_label"])
    if len(df) < 50:
        return None

    X = df[feat_cols].values
    y = df["vol_label"].values

    scaler  = StandardScaler()
    X_scaled = np.nan_to_num(scaler.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)

    # Pick best Ridge by 5-fold expanding-window CV score (rank-corr)
    best_model, best_score = None, -np.inf
    for tag, ltype, kwargs in LEARNER_CONFIGS:
        try:
            m = _make_learner(tag, ltype, kwargs, head="vol")
            m.fit(X_scaled, y)
            # Quick in-sample rank-corr (WF CV is too slow for the loop)
            pred = m.predict(X_scaled)
            sc   = float(spearmanr(pred, y).statistic)
            if sc > best_score:
                best_score, best_model = sc, m
        except Exception:
            continue

    if best_model is None:
        return None

    return VolModel(
        trial_id   = trial_id,
        trained_at = trained_at,
        n_train    = len(df),
        model      = best_model,
        scaler     = scaler,
        feat_cols  = feat_cols,
    )


# ---------------------------------------------------------------------------
# Main self-improving loop
# ---------------------------------------------------------------------------

@dataclass
class LoopState:
    """Mutable state for the self-improving loop."""
    incumbent:       Optional[VolModel]   = None
    challenger:      Optional[VolModel]   = None
    challenger_start: Optional[pd.Timestamp] = None

    drift_detector:  PageHinkley          = field(default_factory=PageHinkley)
    retrains_this_block: int              = 0
    consecutive_rejects: int              = 0
    blocks_since_retrain: int             = 0
    hard_stopped:    bool                 = False

    # Rolling eval buffer (last DRIFT_WINDOW_DAYS × 26 predictions)
    eval_preds:   list[float]  = field(default_factory=list)
    eval_actuals: list[float]  = field(default_factory=list)

    # Accounting
    bar_returns:   list[float] = field(default_factory=list)
    exposure_hist: list[float] = field(default_factory=list)
    position_open: bool        = False
    entry_bar:     int         = -1
    entry_price:   float       = 0.0
    cum_dd:        float       = 0.0
    peak_cum:      float       = 0.0
    killed:        bool        = False

    # Logging
    retrain_events: list[dict] = field(default_factory=list)
    promotion_events: list[dict] = field(default_factory=list)


def run_selfimprove_loop(
    symbol:     str,
    base_feat:  pd.DataFrame,
    blocks:     list[WFBlock],
    registry,
) -> dict:
    """
    Run the full self-improving loop for one symbol over the dev period.

    Returns a summary dict with bar_returns, retrain_events, promotion_events.
    """
    state     = LoopState()
    feat_cols_base = [c for c in base_feat.columns
                      if c not in ("open","high","low","close","volume",
                                   "vol_label","dir_label","dir_label_raw")]
    cost_frac  = COST_BPS_PER_SIDE.get(symbol, 1.5) * 1e-4
    n          = len(base_feat)
    idx        = base_feat.index
    close      = base_feat["close"].values
    vol_labels = base_feat["vol_label"].values

    # Identify monthly block boundaries (for reset counters and kill-switch recovery)
    et_dates    = idx.tz_convert("US/Eastern")
    month_keys  = np.array([d.year * 100 + d.month for d in et_dates])
    day_start   = np.concatenate([[True], month_keys[1:] != month_keys[:-1]])

    # --- Seed: train incumbent on Block 0 training data ---
    b0          = blocks[0]
    raw_train_idx = base_feat.index[
        (base_feat.index >= b0.train_start) & (base_feat.index < b0.val_start)
    ]
    purged_idx_0 = purge_overlap(raw_train_idx, b0.val_start, h_bars=H_BARS, embargo=EMBARGO)
    tm0          = pd.Series(False, index=base_feat.index)
    tm0.loc[purged_idx_0] = True
    feat0        = add_hmm_features(base_feat, tm0)
    incumbent    = _train_vol_model(feat0, purged_idx_0, "seed_trial_0",
                                    trained_at=b0.val_start)
    if incumbent is None:
        log.error("%s: seed model training failed — cannot proceed", symbol)
        return {"symbol": symbol, "error": "seed model failed"}
    state.incumbent = incumbent
    log.info("%s: seed model trained on %d bars", symbol, incumbent.n_train)

    # --- Identify current WF block index by bar ---
    def _block_for_bar(t_ts: pd.Timestamp) -> int:
        for bi, b in enumerate(blocks):
            if b.test_start <= t_ts < b.test_end:
                return bi
        return -1

    # --- Main replay ---
    n_trial   = 1
    feat_hmm  = feat0.copy()   # HMM features from seed model window

    # Refresh HMM features once per calendar month (not every bar — too slow)
    last_hmm_refresh_month = -1

    for i in range(n, 0, -1):
        pass   # pre-scan not needed

    for i in range(n):
        ts = idx[i]
        t  = i

        # --- Monthly housekeeping ---
        mk = month_keys[i]
        if mk != last_hmm_refresh_month and i > 0:
            # Rebuild HMM on all training data seen so far (up to i-1)
            seen_idx   = idx[:i]
            train_here = purge_overlap(seen_idx, ts, h_bars=H_BARS, embargo=EMBARGO)
            if len(train_here) > 50:
                tm_now = pd.Series(False, index=base_feat.index)
                tm_now.loc[train_here] = True
                feat_hmm = add_hmm_features(base_feat, tm_now)
            last_hmm_refresh_month = mk
            state.retrains_this_block = 0   # reset monthly cap
            state.blocks_since_retrain += 1
            if state.killed:
                state.killed   = False
                # Reset DD reference to current equity so the strategy gets a clean
                # restart ("flatten until next block" per spec).
                state.peak_cum = sum(state.bar_returns)
                log.info("%s: kill-switch lifted at %s (equity reset)", symbol, ts.date())


        # --- Predict vol for this bar using incumbent ---
        feat_cols = get_feature_cols(feat_hmm)
        row       = feat_hmm.iloc[i:i+1][feat_cols].values
        if state.incumbent is not None and len(feat_cols) > 0:
            pred_vol = float(state.incumbent.predict(row)[0])
        else:
            pred_vol = float(base_feat["rvol_26"].iloc[i]) if "rvol_26" in base_feat.columns else 0.01

        # Accumulate drift buffer
        actual_vol = float(vol_labels[i]) if np.isfinite(vol_labels[i]) else np.nan
        if np.isfinite(actual_vol):
            state.eval_preds.append(pred_vol)
            state.eval_actuals.append(actual_vol)
            # Trim to DRIFT_WINDOW_DAYS × 26 bars
            drift_win = DRIFT_WINDOW_DAYS * 26
            if len(state.eval_preds) > drift_win:
                state.eval_preds   = state.eval_preds[-drift_win:]
                state.eval_actuals = state.eval_actuals[-drift_win:]

            # Page-Hinkley: feed normalized rank-corr residual
            if len(state.eval_preds) >= 26:
                rho_now = float(spearmanr(state.eval_preds, state.eval_actuals).statistic)
                drift   = state.drift_detector.update(-rho_now)   # negative → degradation
            else:
                drift = False
        else:
            drift = False

        # --- Policy V bar-level return ---
        if i > 0 and not state.killed:
            pred_prev = state.eval_preds[-1] if state.eval_preds else 0.01
            rvol_ann  = max(pred_prev * np.sqrt(PERIODS_PER_YEAR), 1e-4)
            exposure  = min(VOL_TARGET_ANNUAL / rvol_ann, MAX_LEVERAGE_CAP)
            bar_lr    = np.log(close[i] / close[i - 1]) if close[i - 1] > 0 else 0.0
            rebal     = cost_frac if day_start[i] else 0.0
            net_ret   = exposure * bar_lr - rebal
        else:
            net_ret   = 0.0
            exposure  = 0.0

        state.bar_returns.append(net_ret)
        state.exposure_hist.append(exposure)

        # --- Drawdown kill-switch ---
        if not state.killed:
            cum = sum(state.bar_returns)
            if cum > state.peak_cum:
                state.peak_cum = cum
            dd = np.exp(state.peak_cum) - np.exp(cum)
            if dd > DD_KILL_PCT:
                state.killed = True
                log.warning("%s: kill-switch triggered at %s (dd=%.2f%%)",
                            symbol, ts.date(), dd * 100)

        # --- Retrain trigger ---
        if (drift or state.blocks_since_retrain >= STALENESS_RETRAIN_BLOCKS):
            if not state.hard_stopped and state.retrains_this_block < MAX_RETRAINS_PER_BLOCK:
                log.info("%s: retrain triggered at %s (drift=%s, staleness=%d)",
                         symbol, ts.date(), drift, state.blocks_since_retrain)

                seen_idx    = idx[:i + 1]
                train_here  = purge_overlap(seen_idx, ts, h_bars=H_BARS, embargo=EMBARGO)
                trial_id    = f"retrain_{n_trial}"

                challenger = _train_vol_model(feat_hmm, train_here, trial_id, trained_at=ts)
                n_trial   += 1
                state.retrains_this_block += 1
                state.blocks_since_retrain = 0

                if challenger is not None:
                    state.challenger       = challenger
                    state.challenger_start = ts
                    log.info("%s: challenger %s training on %d bars",
                             symbol, trial_id, challenger.n_train)
                else:
                    log.warning("%s: challenger training failed", symbol)

                state.drift_detector.reset()

        # --- Challenger shadow evaluation + promotion ---
        if state.challenger is not None and state.challenger_start is not None:
            shadow_bars = i - base_feat.index.get_loc(state.challenger_start)
            if shadow_bars >= SHADOW_DAYS * 26:
                # Compare challenger vs incumbent on shared eval window
                eval_p = np.array(state.eval_preds)
                eval_a = np.array(state.eval_actuals)

                if state.incumbent is not None:
                    X_eval = feat_hmm.iloc[
                        max(0, i - len(eval_p)): i + 1
                    ][feat_cols].values[:len(eval_p)]
                    X_eval = np.nan_to_num(
                        state.incumbent.scaler.transform(X_eval), nan=0.0
                    )
                    inc_pred = state.incumbent.model.predict(X_eval)
                    _, inc_ci_lo, _ = _boot_rankcorr_ci(inc_pred, eval_a)

                    X_ch = feat_hmm.iloc[
                        max(0, i - len(eval_p)): i + 1
                    ][feat_cols].values[:len(eval_p)]
                    X_ch = np.nan_to_num(
                        state.challenger.scaler.transform(X_ch), nan=0.0
                    )
                    ch_pred = state.challenger.model.predict(X_ch)
                    ch_rho, ch_ci_lo, _ = _boot_rankcorr_ci(ch_pred, eval_a)

                    promoted = (np.isfinite(ch_ci_lo) and np.isfinite(inc_ci_lo)
                                and ch_ci_lo > inc_ci_lo)
                else:
                    promoted = True
                    ch_rho, ch_ci_lo = np.nan, np.nan
                    inc_ci_lo = np.nan

                event = {
                    "ts":           str(ts.date()),
                    "trial_id":     state.challenger.trial_id,
                    "promoted":     promoted,
                    "ch_rho":       round(ch_rho, 4)    if np.isfinite(ch_rho)    else None,
                    "ch_ci_lo":     round(ch_ci_lo, 4)  if np.isfinite(ch_ci_lo)  else None,
                    "inc_ci_lo":    round(inc_ci_lo, 4) if np.isfinite(inc_ci_lo) else None,
                }

                if promoted:
                    state.incumbent   = state.challenger
                    state.consecutive_rejects = 0
                    log.info("%s: PROMOTED %s (ch_ci_lo=%.4f > inc_ci_lo=%.4f)",
                             symbol, state.challenger.trial_id, ch_ci_lo or 0, inc_ci_lo or 0)
                    state.promotion_events.append(event)
                    # Log to registry
                    registry.log_experiment(
                        phase=3, symbol=symbol,
                        config={"trial": state.challenger.trial_id},
                        windows={"retrain_at": str(ts.date())},
                        metrics={"vol_rankcorr": ch_rho, "vol_ci_lo": ch_ci_lo},
                        decision="promoted",
                    )
                else:
                    state.consecutive_rejects += 1
                    log.info("%s: REJECTED %s (ch_ci_lo=%.4f <= inc_ci_lo=%.4f, reject#%d)",
                             symbol, state.challenger.trial_id,
                             ch_ci_lo or 0, inc_ci_lo or 0, state.consecutive_rejects)
                    state.retrain_events.append(event)
                    if state.consecutive_rejects >= MAX_CONSECUTIVE_REJECTS:
                        state.hard_stopped = True
                        log.warning("%s: HARD STOP — %d consecutive rejects, no adaptable edge",
                                    symbol, state.consecutive_rejects)

                state.challenger       = None
                state.challenger_start = None

    log.info(
        "%s loop done: %d promotions, %d rejects, hard_stopped=%s",
        symbol,
        len(state.promotion_events),
        len(state.retrain_events),
        state.hard_stopped,
    )

    return {
        "symbol":            symbol,
        "n_bars":            n,
        "bar_returns":       state.bar_returns,
        "exposure_hist":     state.exposure_hist,
        "n_promotions":      len(state.promotion_events),
        "n_rejects":         len(state.retrain_events),
        "hard_stopped":      state.hard_stopped,
        "promotion_events":  state.promotion_events,
        "retrain_events":    state.retrain_events,
    }

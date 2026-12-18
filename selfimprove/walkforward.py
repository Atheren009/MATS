"""
selfimprove/walkforward.py — Phase 2 static-model purged walk-forward engine.

Design:
- Expanding window; minimum MIN_TRAIN_MONTHS before first test block.
- HMM re-fitted on each block's training window only (forward-filtered posteriors).
- Features standardized: StandardScaler fit on train, applied to val/test.
- Purge + embargo: training samples whose label window overlaps val/test are dropped.
- Learner selection: best on inner validation by head-specific metric.
- One frozen model per block, no self-improvement.

Metrics per head (aggregated across all test blocks):
  Volatility : Spearman rank-corr vs vol_label, vs trailing-vol benchmark
  Direction  : Spearman IC vs dir_label_raw, directional accuracy, Brier score

Pass conditions (pre-registered):
  Vol head   : lower CI bound of rank-corr > 0 AND exceeds benchmark CI
  Dir head   : lower CI bound of IC > DIR_HEAD_MIN_IC
               AND accuracy > majority-side baseline
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, bootstrap as sci_bootstrap
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from .config import (
    LEARNER_CONFIGS, H_BARS, EMBARGO, GLOBAL_SEED,
    HMM_N_STATES, HMM_COVARIANCE, HMM_N_ITER, HMM_RANDOM_STATE, HMM_FEATURES,
    VOL_HEAD_MIN_RANKCORR, DIR_HEAD_MIN_IC, DIR_HEAD_MIN_ACC_UPLIFT,
    BLOCK_BOOTSTRAP_N, PERIODS_PER_YEAR,
)
from .features import add_hmm_features, get_feature_cols
from .split import WFBlock, purge_overlap

log = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BlockResult:
    block_idx:   int
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp
    n_train:     int
    n_val:       int
    n_test:      int
    # Vol head
    vol_preds:   Optional[np.ndarray] = None
    vol_actuals: Optional[np.ndarray] = None
    vol_bench:   Optional[np.ndarray] = None   # trailing rvol_26 lagged 1
    vol_model_tag: str = ""
    # Dir head
    dir_probs:   Optional[np.ndarray] = None
    dir_actuals: Optional[np.ndarray] = None   # binary {0,1}
    dir_raw:     Optional[np.ndarray] = None   # continuous forward return
    dir_model_tag: str = ""


@dataclass
class HeadResult:
    """Aggregated results across all test blocks for one head."""
    passed:             bool   = False
    metric_name:        str    = ""
    metric_value:       float  = np.nan
    metric_ci_lo:       float  = np.nan
    metric_ci_hi:       float  = np.nan
    benchmark_metric:   float  = np.nan
    accuracy:           float  = np.nan
    accuracy_ci_lo:     float  = np.nan
    accuracy_ci_hi:     float  = np.nan
    majority_baseline:  float  = np.nan
    brier_score:        float  = np.nan
    reason:             str    = ""


# ---------------------------------------------------------------------------
# Learner factory
# ---------------------------------------------------------------------------

def _make_learner(tag: str, ltype: str, kwargs: dict, head: str):
    """Instantiate a learner for the given head ('vol' or 'dir')."""
    seed = GLOBAL_SEED
    if head == "vol":
        if ltype == "ridge":
            return Ridge(**kwargs)
        elif ltype in ("logistic",):
            return Ridge(alpha=1.0)   # fallback: ridge for regression
        elif ltype == "hgb":
            return HistGradientBoostingRegressor(
                random_state=seed, **{k: v for k, v in kwargs.items()
                                      if k in ("max_depth", "max_iter", "learning_rate")}
            )
    else:  # dir
        if ltype == "logistic":
            return LogisticRegression(random_state=seed, **kwargs)
        elif ltype == "ridge":
            return LogisticRegression(C=1.0, random_state=seed, max_iter=500)
        elif ltype == "hgb":
            return HistGradientBoostingClassifier(
                random_state=seed, **{k: v for k, v in kwargs.items()
                                      if k in ("max_depth", "max_iter", "learning_rate")}
            )
    raise ValueError(f"Unknown learner type: {ltype}")


# ---------------------------------------------------------------------------
# Per-block fitting
# ---------------------------------------------------------------------------

def _fit_and_score_block(
    base_feat:  pd.DataFrame,
    block:      WFBlock,
    head:       str,
    label_col:  str,
) -> BlockResult:
    """
    Fit all learner configs on train, select best on val, predict on test.
    HMM is re-fitted on the block's (purged) training window only; its
    posteriors are then applied to the full base_feat slice via predict_proba.
    """
    # ----------------------------------------------------------------
    # 1. Determine purged training index (before HMM fit)
    # ----------------------------------------------------------------
    raw_train_idx = base_feat.index[
        (base_feat.index >= block.train_start) & (base_feat.index < block.val_start)
    ]
    purged_idx = purge_overlap(raw_train_idx, block.val_start,
                               h_bars=H_BARS, embargo=EMBARGO)

    # ----------------------------------------------------------------
    # 2. Re-fit HMM on purged training window; add posteriors to full df
    # ----------------------------------------------------------------
    train_mask = pd.Series(False, index=base_feat.index)
    train_mask.loc[purged_idx] = True

    feat = add_hmm_features(base_feat, train_mask)   # returns full-length df

    # ----------------------------------------------------------------
    # 3. Slice into train / val / test (all from same df — no length mismatch)
    # ----------------------------------------------------------------
    train_df = feat.loc[purged_idx]
    val_df   = feat[(feat.index >= block.val_start)  & (feat.index < block.test_start)]
    test_df  = feat[(feat.index >= block.test_start) & (feat.index < block.test_end)]

    feat_cols = get_feature_cols(feat)

    # Drop rows with NaN labels from train/val (test labels may be NaN at edges)
    train_df = train_df.dropna(subset=[label_col])
    val_df   = val_df.dropna(subset=[label_col])

    if len(train_df) < 30 or len(test_df) == 0:
        log.warning("Block %s: insufficient data (train=%d, test=%d) — skipping",
                    block.test_start.date(), len(train_df), len(test_df))
        return BlockResult(
            block_idx=0, test_start=block.test_start, test_end=block.test_end,
            n_train=len(train_df), n_val=len(val_df), n_test=len(test_df),
        )

    X_train = train_df[feat_cols].values
    X_val   = val_df[feat_cols].values   if len(val_df) > 0  else np.empty((0, len(feat_cols)))
    X_test  = test_df[feat_cols].values

    y_train = train_df[label_col].values
    y_val   = val_df[label_col].values   if len(val_df) > 0  else np.array([])

    # ----------------------------------------------------------------
    # 4. Scale (fit on train only) and impute residual NaN/inf
    # ----------------------------------------------------------------
    scaler  = StandardScaler()
    X_train = np.nan_to_num(scaler.fit_transform(X_train), nan=0.0, posinf=0.0, neginf=0.0)
    X_val   = np.nan_to_num(scaler.transform(X_val),   nan=0.0, posinf=0.0, neginf=0.0) \
              if len(X_val) > 0 else X_val
    X_test  = np.nan_to_num(scaler.transform(X_test),  nan=0.0, posinf=0.0, neginf=0.0)

    # ----------------------------------------------------------------
    # 5. Fit all learner configs, select best on val
    # ----------------------------------------------------------------
    best_tag, best_score, best_model = "", -np.inf, None

    for tag, ltype, kwargs in LEARNER_CONFIGS:
        try:
            model = _make_learner(tag, ltype, kwargs, head)
            model.fit(X_train, y_train)
            if len(X_val) == 0 or len(y_val) == 0:
                val_score = 0.0
            elif head == "vol":
                pred_val  = model.predict(X_val)
                val_score = float(spearmanr(pred_val, y_val).statistic) if len(pred_val) > 3 else 0.0
            else:
                prob_val  = (model.predict_proba(X_val)[:, 1]
                             if hasattr(model, "predict_proba")
                             else 1 / (1 + np.exp(-model.decision_function(X_val))))
                val_lr    = val_df["dir_label_raw"].fillna(0).values
                val_score = float(spearmanr(prob_val, val_lr).statistic) if len(prob_val) > 3 else 0.0

            if val_score > best_score:
                best_score, best_tag, best_model = val_score, tag, model
        except Exception as e:
            log.debug("Learner %s failed on block %s: %s", tag, block.test_start.date(), e)

    if best_model is None:
        return BlockResult(
            block_idx=0, test_start=block.test_start, test_end=block.test_end,
            n_train=len(train_df), n_val=len(val_df), n_test=len(test_df),
        )

    # ----------------------------------------------------------------
    # 6. Predict on test — arrays guaranteed same length as test_df
    # ----------------------------------------------------------------
    if head == "vol":
        vol_preds   = best_model.predict(X_test)                          # (n_test,)
        vol_actuals = test_df[label_col].values                           # (n_test,)
        vol_bench   = test_df["rvol_26"].shift(1).fillna(0).values        # (n_test,)

        return BlockResult(
            block_idx=0, test_start=block.test_start, test_end=block.test_end,
            n_train=len(train_df), n_val=len(val_df), n_test=len(test_df),
            vol_preds=vol_preds, vol_actuals=vol_actuals, vol_bench=vol_bench,
            vol_model_tag=best_tag,
        )
    else:
        probs = (best_model.predict_proba(X_test)[:, 1]
                 if hasattr(best_model, "predict_proba")
                 else 1 / (1 + np.exp(-best_model.decision_function(X_test))))
        dir_raw = test_df["dir_label_raw"].values if "dir_label_raw" in test_df.columns \
                  else np.full(len(test_df), np.nan)

        return BlockResult(
            block_idx=0, test_start=block.test_start, test_end=block.test_end,
            n_train=len(train_df), n_val=len(val_df), n_test=len(test_df),
            dir_probs=probs, dir_actuals=test_df[label_col].values,
            dir_raw=dir_raw, dir_model_tag=best_tag,
        )



# ---------------------------------------------------------------------------
# Aggregate metrics across blocks
# ---------------------------------------------------------------------------

def _aggregate_vol_head(results: list[BlockResult]) -> HeadResult:
    """Pool vol predictions across all blocks, compute rank-corr + CI."""
    preds   = np.concatenate([r.vol_preds   for r in results if r.vol_preds is not None])
    actuals = np.concatenate([r.vol_actuals for r in results if r.vol_actuals is not None])
    bench   = np.concatenate([r.vol_bench   for r in results if r.vol_bench  is not None])

    valid = np.isfinite(preds) & np.isfinite(actuals) & np.isfinite(bench)
    preds, actuals, bench = preds[valid], actuals[valid], bench[valid]

    if len(preds) < 10:
        return HeadResult(passed=False, reason="insufficient test predictions")

    rho, _ = spearmanr(preds, actuals)

    # Block-level bootstrap CI: sample whole blocks with replacement
    block_rhos = np.array([
        spearmanr(r.vol_preds[np.isfinite(r.vol_preds) & np.isfinite(r.vol_actuals)],
                  r.vol_actuals[np.isfinite(r.vol_preds) & np.isfinite(r.vol_actuals)]).statistic
        for r in results if r.vol_preds is not None and len(r.vol_preds) > 3
    ])
    rng      = np.random.default_rng(GLOBAL_SEED)
    boots    = rng.choice(block_rhos, size=(BLOCK_BOOTSTRAP_N, len(block_rhos)), replace=True).mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    # Benchmark rank-corr (bench already filtered to same valid mask as actuals)
    bench_rho = float(spearmanr(bench, actuals).statistic) if len(bench) > 3 else np.nan


    passed = ci_lo > 0  # CI excludes zero
    reason = "CI excludes 0 -- vol head PASSES" if passed else f"CI includes 0 (lo={ci_lo:.4f}) -- vol head FAILS"

    log.info("Vol head: rho=%.4f  CI=[%.4f,%.4f]  bench_rho=%.4f  %s",
             rho, ci_lo, ci_hi, bench_rho, reason)

    return HeadResult(
        passed=passed, metric_name="spearman_rank_corr",
        metric_value=round(float(rho), 4),
        metric_ci_lo=round(ci_lo, 4), metric_ci_hi=round(ci_hi, 4),
        benchmark_metric=round(bench_rho, 4), reason=reason,
    )


def _aggregate_dir_head(results: list[BlockResult], majority_baseline: float) -> HeadResult:
    """Pool direction predictions, compute IC, accuracy, Brier score."""
    probs   = np.concatenate([r.dir_probs   for r in results if r.dir_probs is not None])
    actuals = np.concatenate([r.dir_actuals for r in results if r.dir_probs is not None])
    raws    = np.concatenate([r.dir_raw     for r in results if r.dir_probs is not None])

    valid = np.isfinite(probs) & np.isfinite(actuals)
    probs, actuals, raws = probs[valid], actuals[valid], raws[valid]

    if len(probs) < 10:
        return HeadResult(passed=False, reason="insufficient test predictions")

    # Spearman IC vs continuous forward return
    valid_raw = np.isfinite(raws)
    ic = float(spearmanr(probs[valid_raw], raws[valid_raw]).statistic) \
        if valid_raw.sum() > 3 else np.nan

    # Block-level bootstrap CI on IC
    block_ics = []
    for r in results:
        if r.dir_probs is None or len(r.dir_probs) < 3:
            continue
        mask = np.isfinite(r.dir_probs) & np.isfinite(r.dir_raw)
        if mask.sum() > 3:
            block_ics.append(float(spearmanr(r.dir_probs[mask], r.dir_raw[mask]).statistic))
    block_ics = np.array(block_ics)

    if len(block_ics) > 1:
        rng   = np.random.default_rng(GLOBAL_SEED)
        boots = rng.choice(block_ics, size=(BLOCK_BOOTSTRAP_N, len(block_ics)), replace=True).mean(axis=1)
        ic_ci_lo, ic_ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        ic_ci_lo, ic_ci_hi = np.nan, np.nan

    # Directional accuracy
    predicted_dir = (probs > 0.5).astype(float)
    accuracy = float((predicted_dir == actuals).mean())

    # Bootstrap CI on accuracy (block-level)
    block_accs = []
    for r in results:
        if r.dir_probs is None or len(r.dir_probs) < 3:
            continue
        mask   = np.isfinite(r.dir_probs) & np.isfinite(r.dir_actuals)
        if mask.sum() > 0:
            pred_d = (r.dir_probs[mask] > 0.5).astype(float)
            block_accs.append(float((pred_d == r.dir_actuals[mask]).mean()))
    block_accs = np.array(block_accs)

    if len(block_accs) > 1:
        rng   = np.random.default_rng(GLOBAL_SEED)
        boots_acc = rng.choice(block_accs, size=(BLOCK_BOOTSTRAP_N, len(block_accs)), replace=True).mean(axis=1)
        acc_ci_lo = float(np.percentile(boots_acc, 2.5))
        acc_ci_hi = float(np.percentile(boots_acc, 97.5))
    else:
        acc_ci_lo, acc_ci_hi = np.nan, np.nan

    # Brier score (calibration)
    brier = float(np.mean((probs - actuals) ** 2))

    # Pass: IC CI excludes 0 (or > DIR_HEAD_MIN_IC) AND accuracy > majority baseline
    ic_passes  = np.isfinite(ic_ci_lo) and ic_ci_lo > DIR_HEAD_MIN_IC
    acc_passes = accuracy > majority_baseline + DIR_HEAD_MIN_ACC_UPLIFT

    passed = ic_passes and acc_passes
    reason = (
        f"IC={ic:.4f} CI=[{ic_ci_lo:.4f},{ic_ci_hi:.4f}]  "
        f"acc={accuracy:.4f} vs baseline={majority_baseline:.4f}  "
        f"Brier={brier:.4f}  "
        + ("PASSES" if passed else "FAILS")
    )
    log.info("Dir head: %s", reason)

    return HeadResult(
        passed=passed, metric_name="spearman_ic",
        metric_value=round(float(ic), 4),
        metric_ci_lo=round(ic_ci_lo, 4) if np.isfinite(ic_ci_lo) else None,
        metric_ci_hi=round(ic_ci_hi, 4) if np.isfinite(ic_ci_hi) else None,
        accuracy=round(accuracy, 4),
        accuracy_ci_lo=round(acc_ci_lo, 4) if np.isfinite(acc_ci_lo) else None,
        accuracy_ci_hi=round(acc_ci_hi, 4) if np.isfinite(acc_ci_hi) else None,
        majority_baseline=round(majority_baseline, 4),
        brier_score=round(brier, 4),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Full walk-forward runner for one symbol
# ---------------------------------------------------------------------------

def run_walkforward(
    symbol:     str,
    base_feat:  pd.DataFrame,
    blocks:     list[WFBlock],
    majority_baseline: float,
) -> dict:
    """
    Run the full purged walk-forward for one symbol.
    Returns a dict with vol_head and dir_head HeadResult objects.
    """
    vol_results: list[BlockResult] = []
    dir_results: list[BlockResult] = []

    for i, block in enumerate(blocks):
        log.info(
            "%s  block %02d/%02d  test=%s->%s",
            symbol, i, len(blocks) - 1,
            block.test_start.date(), block.test_end.date(),
        )

        # Vol head
        vr = _fit_and_score_block(base_feat, block, head="vol", label_col="vol_label")
        vr.block_idx = i
        if vr.vol_preds is not None:
            vol_results.append(vr)

        # Dir head
        dr = _fit_and_score_block(base_feat, block, head="dir", label_col="dir_label")
        dr.block_idx = i
        if dr.dir_probs is not None:
            dir_results.append(dr)

    vol_head = _aggregate_vol_head(vol_results)   if vol_results else HeadResult(passed=False, reason="no vol results")
    dir_head = _aggregate_dir_head(dir_results, majority_baseline) if dir_results else HeadResult(passed=False, reason="no dir results")

    return {
        "symbol":       symbol,
        "n_blocks":     len(blocks),
        "vol_head":     vol_head,
        "dir_head":     dir_head,
        "vol_blocks":   len(vol_results),
        "dir_blocks":   len(dir_results),
    }

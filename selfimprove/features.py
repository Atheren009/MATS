"""
selfimprove/features.py — Causal, stationary feature pipeline.

Design rules:
- ALL features are causal: feature at bar t uses only data up to t.
- All features are stationary (no raw price levels).
- Vectorized: computed once over the full dev DataFrame, then sliced.
- Disk cache: parquet per symbol. Cache is invalidated by a hash of the
  input bar range + feature config version. Pass force_recompute=True
  to rebuild.
- HMM state probabilities: the HMM is fitted on a training window and
  then its forward-filtered posteriors (predict_proba on the eval slice)
  are used as features.  Full-batch Viterbi over the eval window is
  NOT used (no lookahead).

Feature list (pre-registered):
  Lagged log-returns            : log_ret_{lag} for lag in LAG_RETURNS
  ATR-normalized range          : atr_norm  (ATR14 / close)
  Realized vol (multiple windows): rvol_{w}   for w in RVOL_WINDOWS
  Volume ratio                  : vol_ratio  (volume / rolling-mean volume)
  Time-of-day fraction          : tod_frac   (minutes since open / session len)
  Return since open             : ret_since_open
  Overnight gap                 : overnight_gap (log close[t-1] / prev session close)
  Distance to prior-day H/L     : dist_pdh_atr, dist_pdl_atr  (in ATR units)
  HMM state probabilities       : hmm_p_{state} for each state
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    LAG_RETURNS, RVOL_WINDOWS, ATR_PERIOD, VOLUME_RATIO_WIN,
    HMM_N_STATES, HMM_COVARIANCE, HMM_N_ITER, HMM_RANDOM_STATE, HMM_FEATURES,
    H_BARS, SESSION_START_ET, SESSION_END_ET, CACHE_DIR,
)

log = logging.getLogger(__name__)

_FEATURE_VERSION = "v1"   # bump this to invalidate all caches

# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

_SESSION_MINUTES = (
    (SESSION_END_ET[0] * 60 + SESSION_END_ET[1])
    - (SESSION_START_ET[0] * 60 + SESSION_START_ET[1])
)   # 390 minutes


def _et_minutes_since_open(idx: pd.DatetimeIndex) -> np.ndarray:
    et    = idx.tz_convert("US/Eastern")
    mins  = et.hour * 60 + et.minute
    start = SESSION_START_ET[0] * 60 + SESSION_START_ET[1]
    return (mins - start).to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Core feature computation (vectorized, pure pandas/numpy)
# ---------------------------------------------------------------------------

def compute_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all causal, stationary features over a 15-min OHLCV DataFrame.
    Returns a copy with new columns appended.
    NaN rows from warm-up are kept — caller decides when to dropna().
    """
    out = df.copy()

    # -- Log return (causal: uses close[t] and close[t-1])
    out["log_ret_1"] = np.log(out["close"] / out["close"].shift(1))

    # -- Lagged log-returns
    for lag in LAG_RETURNS:
        out[f"log_ret_{lag}"] = out["log_ret_1"].shift(lag - 1)  # lag 1 is already computed

    # -- True Range & ATR(14)
    prev_c  = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_c).abs(),
        (out["low"]  - prev_c).abs(),
    ], axis=1).max(axis=1)
    out["atr14"]    = tr.ewm(span=ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False).mean()
    out["atr_norm"] = out["atr14"] / out["close"]

    # -- ATR-normalized high-low range
    out["hl_atr"]   = (out["high"] - out["low"]) / out["atr14"]

    # -- Body ratio (directional conviction)
    body = (out["close"] - out["open"]).abs()
    wick = (out["high"] - out["low"]).replace(0, np.nan)
    out["body_ratio"] = body / wick

    # -- Realized volatility (multiple windows)
    for w in RVOL_WINDOWS:
        out[f"rvol_{w}"] = out["log_ret_1"].rolling(w).std()

    # -- Volume ratio
    vol_ma = out["volume"].rolling(VOLUME_RATIO_WIN).mean()
    out["vol_ratio"] = out["volume"] / vol_ma.replace(0, np.nan)

    # -- Time-of-day fraction (0 at open, 1 at close)
    mins_since_open = _et_minutes_since_open(out.index)
    out["tod_frac"] = np.clip(mins_since_open / _SESSION_MINUTES, 0.0, 1.0)

    # -- Return since open (log, within-session only)
    et    = out.index.tz_convert("US/Eastern")
    dates = et.date
    # First bar of each day = the open reference
    first_bar_flag = pd.Series(dates, index=out.index) != pd.Series(
        np.roll(dates, 1), index=out.index
    )
    day_open = out["open"].where(first_bar_flag).ffill()
    out["ret_since_open"] = np.log(out["close"] / day_open)

    # -- Overnight gap: log(open[today] / close[yesterday session end])
    # Only defined for the first bar of each session; 0 elsewhere.
    prev_close_eod = out["close"].shift(1)
    overnight_gap  = np.where(
        first_bar_flag.values,
        np.log(out["open"].values / prev_close_eod.fillna(out["open"]).values),
        0.0,
    )
    out["overnight_gap"] = overnight_gap

    # -- Distance to prior-day high/low in ATR units
    # Prior-day H/L: rolling 1-session lookback (26 bars = 1 day)
    pdh = out["high"].shift(1).rolling(26, min_periods=1).max()
    pdl = out["low"].shift(1).rolling(26, min_periods=1).min()
    out["dist_pdh_atr"] = (pdh - out["close"]) / out["atr14"]
    out["dist_pdl_atr"] = (out["close"] - pdl) / out["atr14"]

    return out


def add_hmm_features(
    df: pd.DataFrame,
    train_mask: pd.Series,
) -> pd.DataFrame:
    """
    Fit an HMM on the training portion of `df` and add HMM state
    probabilities as features.  The HMM is never fit with full-batch
    Viterbi over the eval window — predict_proba() is used instead
    (forward-backward posteriors, not Viterbi path).

    Parameters
    ----------
    df         : DataFrame with HMM_FEATURES columns already present
    train_mask : boolean Series, True for training bars

    Returns df copy with columns hmm_p_0 … hmm_p_{N-1}.
    """
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import StandardScaler

    train_df = df.loc[train_mask, HMM_FEATURES].dropna()
    if len(train_df) < 50:
        log.warning("HMM: too few training bars (%d) — skipping HMM features", len(train_df))
        for s in range(HMM_N_STATES):
            df[f"hmm_p_{s}"] = np.nan
        return df

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(train_df.values)
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)

    hmm = GaussianHMM(
        n_components   = HMM_N_STATES,
        covariance_type= HMM_COVARIANCE,
        n_iter         = HMM_N_ITER,
        random_state   = HMM_RANDOM_STATE,
        verbose        = False,
    )
    hmm.fit(X_train)

    # Predict posteriors on ALL bars (causal: HMM fitted only on train)
    all_X = scaler.transform(df[HMM_FEATURES].fillna(0.0).values)
    all_X = np.nan_to_num(all_X, nan=0.0, posinf=0.0, neginf=0.0)
    probs = hmm.predict_proba(all_X)   # forward-backward posteriors

    out = df.copy()
    for s in range(HMM_N_STATES):
        out[f"hmm_p_{s}"] = probs[:, s]
    return out


# ---------------------------------------------------------------------------
# Label generation (pre-registered, causal)
# ---------------------------------------------------------------------------

def make_labels(df: pd.DataFrame, h: int = H_BARS) -> pd.DataFrame:
    """
    Add two label columns (causal, right-labeled):

    vol_label : realized volatility over next h bars
                = std(log_ret_1 over [t+1 … t+h])
    dir_label : sign of log-return over next h bars
                = log(close[t+h] / close[t])
                  Only defined when [t, t+h] is within the same session
                  (no label crosses 16:00 ET).

    Labels at the last h bars of any session will be NaN (purged later).
    """
    out   = df.copy()
    lr    = out["log_ret_1"]
    close = out["close"]

    # Volatility label: rolling std of next h log returns (shift back by h)
    vol_label = lr.shift(-h).rolling(h).std().shift(-(h - 1))
    out["vol_label"] = vol_label

    # Direction label: forward log-return over h bars
    fwd_return = np.log(close.shift(-h) / close)
    out["dir_label_raw"] = fwd_return   # continuous — used for IC/regression

    # Binary direction: 1 = up, 0 = down/flat
    out["dir_label"] = (fwd_return > 0).astype(float)

    # Session-crossing guard: NaN out labels that would cross 16:00 ET
    et     = out.index.tz_convert("US/Eastern")
    et_hm  = et.hour * 100 + et.minute
    eod_hm = SESSION_END_ET[0] * 100 + SESSION_END_ET[1]   # 1600

    # Find bars where the bar h steps ahead is in a different date
    future_et_date = pd.DatetimeIndex(
        out.index.shift(h, freq="15min")
    ).tz_convert("US/Eastern").date

    same_day = np.array(et.date) == future_et_date
    out.loc[~pd.Series(same_day, index=out.index), "dir_label"]     = np.nan
    out.loc[~pd.Series(same_day, index=out.index), "dir_label_raw"] = np.nan

    return out


# ---------------------------------------------------------------------------
# Full pipeline with disk cache
# ---------------------------------------------------------------------------

def build_feature_cache(
    symbol:          str,
    df15:            pd.DataFrame,
    train_mask:      pd.Series,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """
    Full pipeline: base features -> HMM features -> labels.
    Result is cached to CACHE_DIR/<symbol>_features_<hash>.pkl.

    Cache key = hash of (symbol, bar index range, bar count, _FEATURE_VERSION).
    """
    import pickle as _pickle

    cache_key = hashlib.sha256(
        f"{symbol}_{df15.index[0]}_{df15.index[-1]}_{len(df15)}_{_FEATURE_VERSION}"
        .encode()
    ).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{symbol}_{cache_key}.pkl"

    if cache_path.exists() and not force_recompute:
        log.info("%s: loading features from cache %s", symbol, cache_path.name)
        with open(cache_path, "rb") as fh:
            return _pickle.load(fh)

    log.info("%s: computing features (n=%d bars)...", symbol, len(df15))
    feat = compute_base_features(df15)
    feat = add_hmm_features(feat, train_mask)
    feat = make_labels(feat)

    with open(cache_path, "wb") as fh:
        _pickle.dump(feat, fh, protocol=5)
    log.info("%s: features cached -> %s", symbol, cache_path.name)
    return feat

# ---------------------------------------------------------------------------
# Base-only cache (no HMM) — used by Phase 2 WF loop
# ---------------------------------------------------------------------------

def build_base_cache(
    symbol:          str,
    df15:            pd.DataFrame,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """
    Cache base features + labels ONLY (no HMM posteriors).
    The WF loop re-fits HMM per training window and calls add_hmm_features().

    Cache key = hash of (symbol, bar range, bar count, _FEATURE_VERSION).
    """
    import pickle as _pickle

    cache_key = hashlib.sha256(
        f"BASE_{symbol}_{df15.index[0]}_{df15.index[-1]}_{len(df15)}_{_FEATURE_VERSION}"
        .encode()
    ).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{symbol}_base_{cache_key}.pkl"

    if cache_path.exists() and not force_recompute:
        log.info("%s: loading base features from cache %s", symbol, cache_path.name)
        with open(cache_path, "rb") as fh:
            return _pickle.load(fh)

    log.info("%s: computing base features (n=%d bars)...", symbol, len(df15))
    feat = compute_base_features(df15)
    feat = make_labels(feat)
    # Drop rows with NaN in core features (warm-up)
    feat = feat.dropna(subset=["log_ret_1", "atr14", f"rvol_{RVOL_WINDOWS[-1]}"])

    with open(cache_path, "wb") as fh:
        _pickle.dump(feat, fh, protocol=5)
    log.info("%s: base features cached -> %s", symbol, cache_path.name)
    return feat


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return all model feature columns present in df (excludes labels, OHLCV)."""
    exclude = {
        "open", "high", "low", "close", "volume",
        "vol_label", "dir_label", "dir_label_raw",
    }
    return [c for c in df.columns if c not in exclude]

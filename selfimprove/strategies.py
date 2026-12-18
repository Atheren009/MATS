"""
selfimprove/strategies.py — Pre-registered candidate strategy implementations.

All strategies share the same interface:
    generate_signals(df15: pd.DataFrame, train_end: pd.Timestamp) -> pd.Series

Returns a Series aligned to df15.index with values:
    +1  = long
    -1  = short
     0  = flat (no trade)

Rules (pre-registered, frozen before seeing OOS results):

A. ema_baseline
   EMA(9) crosses EMA(21) in HMM-trending regime.
   Trend bias: only long when close > EMA(200); only short when close < EMA(200).
   Quality filters: rel_volume > 1.1, body_ratio > 0.50.
   Session: 09:45–15:15 ET only.
   This is the existing anchor — preserved exactly.

B. intraday_momentum
   Sign of lagged 2-bar log-return: if sum(log_ret[-2:-1]) > 0 => long, else short.
   Only enter when tod_frac > 0.10 (skip first 15 mins) and < 0.85 (skip last ~35 mins).
   No regime filter — pure price-based.

C. opening_range_breakout (ORB)
   Use the first two 15-min bars (09:30, 09:45 ET) as the range.
   Entry signal fires at 10:00 bar IF close > range_high (long) or close < range_low (short).
   ORB range is computed from the day's 09:30 and 09:45 bars only.
   Only one trade per day per direction.
   Session: entry only between 10:00–14:30 ET.

D. time_of_day_baseline (TOD)
   Mean forward H_BARS log-return by time-of-day bucket (15-min bucket index 0..25).
   Estimated on TRAINING data only.
   At test time: signal = sign(bucket_mean) if |bucket_mean| > TOD_EDGE_THRESH.
   Pure null-model calibration check.

E. cash (flat benchmark) — all zeros, no trades.
F. buy_and_hold — handled in benchmarks.py, not as a signal strategy.

Implementation rules:
- All features computed from df15 only (no future bars).
- EMA/RSI computed with ewm/rolling, fully causal.
- HMM for strategy A is passed in as a pre-fit object (fitted on training window only).
- Strategies B, C, D require no fitted model.
- Every strategy returns a binary {-1, 0, +1} Series.
"""
from __future__ import annotations

import logging
from typing import Optional, Callable

import numpy as np
import pandas as pd

from .config import (
    SESSION_START_ET, SESSION_END_ET, H_BARS, ATR_PERIOD,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pre-registered constants (frozen)
# ---------------------------------------------------------------------------

# Strategy A
EMA_FAST_SPAN    = 9
EMA_SLOW_SPAN    = 21
EMA_TREND_SPAN   = 200
A_VOL_CONFIRM    = 1.1     # rel_volume threshold
A_BODY_CONFIRM   = 0.50    # body_ratio threshold
A_SESSION_START  = 945     # hhmm, 09:45 ET
A_SESSION_END    = 1515    # hhmm, 15:15 ET

# Strategy B
B_LAG_BARS       = 2       # look back 2 bars for momentum
B_TOD_FRAC_MIN   = 0.10    # skip first ~15 min of session (1 bar at 09:30)
B_TOD_FRAC_MAX   = 0.85    # skip last ~35 min

# Strategy C
C_ORB_BARS       = 2       # first 2 bars define the range (09:30, 09:45)
C_SESSION_START  = 1000    # hhmm — earliest ORB entry
C_SESSION_END    = 1430    # hhmm — latest ORB entry

# Strategy D
TOD_EDGE_THRESH  = 0.0001  # minimum |mean return| to issue a signal (10 bps)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _et_hhmm(idx: pd.DatetimeIndex) -> np.ndarray:
    et = idx.tz_convert("US/Eastern")
    return (et.hour * 100 + et.minute).to_numpy()


def _et_dates(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.tz_convert("US/Eastern").date


def _session_minutes(idx: pd.DatetimeIndex) -> np.ndarray:
    """Minutes since session open (09:30 ET) for each bar."""
    et = idx.tz_convert("US/Eastern")
    start = SESSION_START_ET[0] * 60 + SESSION_START_ET[1]
    return (et.hour * 60 + et.minute - start).to_numpy(dtype=float)


def _session_length() -> float:
    return float(
        (SESSION_END_ET[0] * 60 + SESSION_END_ET[1])
        - (SESSION_START_ET[0] * 60 + SESSION_START_ET[1])
    )


# ---------------------------------------------------------------------------
# Strategy A: EMA Momentum Baseline
# ---------------------------------------------------------------------------

def strategy_ema_baseline(
    df15: pd.DataFrame,
    hmm_predict: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
) -> pd.Series:
    """
    EMA(9)/EMA(21) crossover, filtered by HMM trending regime.
    If hmm_predict is None, skip regime filter (pure EMA signals).
    """
    n = len(df15)
    signals = pd.Series(0, index=df15.index, dtype=int, name="ema_baseline")

    close = df15["close"].values
    volume = df15.get("volume", pd.Series(np.nan, index=df15.index)).values

    # EMA features (causal ewm)
    fast_ema = df15["close"].ewm(span=EMA_FAST_SPAN, adjust=False).mean().values
    slow_ema = df15["close"].ewm(span=EMA_SLOW_SPAN, adjust=False).mean().values
    trend_ema = df15["close"].ewm(span=EMA_TREND_SPAN, adjust=False).mean().values

    # Volume ratio (20-bar SMA)
    vol_ma = pd.Series(volume).rolling(20).mean().values
    rel_vol = np.where(vol_ma > 0, volume / vol_ma, np.nan)

    # Body ratio
    body = np.abs(df15["close"].values - df15["open"].values)
    wick = df15["high"].values - df15["low"].values
    body_ratio = np.divide(body, wick, out=np.full_like(body, np.nan), where=wick > 0)

    # HMM regime (optional)
    if hmm_predict is not None:
        regimes = hmm_predict(df15).values
    else:
        regimes = np.full(n, "trending")

    # Session filter
    hhmm = _et_hhmm(df15.index)

    for i in range(1, n):
        if hhmm[i] < A_SESSION_START or hhmm[i] > A_SESSION_END:
            continue

        # Quality filters
        rv = rel_vol[i]
        br = body_ratio[i]
        if np.isnan(rv) or rv < A_VOL_CONFIRM:
            continue
        if np.isnan(br) or br < A_BODY_CONFIRM:
            continue

        # Regime filter
        if hmm_predict is not None and regimes[i] != "trending":
            continue

        # EMA crossover
        f_now, s_now = fast_ema[i], slow_ema[i]
        f_prev, s_prev = fast_ema[i - 1], slow_ema[i - 1]
        trend_bias = int(close[i] > trend_ema[i])

        if f_prev <= s_prev and f_now > s_now:   # bullish crossover
            if trend_bias == 1:
                signals.iloc[i] = 1
        elif f_prev >= s_prev and f_now < s_now:  # bearish crossover
            if trend_bias == 0:
                signals.iloc[i] = -1

    log.info(
        "A/ema_baseline: %d signals (%d long, %d short)",
        (signals != 0).sum(),
        (signals == 1).sum(),
        (signals == -1).sum(),
    )
    return signals


# ---------------------------------------------------------------------------
# Strategy B: Intraday Momentum
# ---------------------------------------------------------------------------

def strategy_intraday_momentum(df15: pd.DataFrame) -> pd.Series:
    """
    Simple 2-bar lagged momentum: if sum of last 2 log-returns > 0 => long.
    Session-time filtered.
    """
    lr = np.log(df15["close"] / df15["close"].shift(1)).fillna(0.0)
    # 2-bar rolling sum of LAGGED log returns (causal)
    mom = lr.shift(1).rolling(B_LAG_BARS).sum()

    signals = pd.Series(0, index=df15.index, dtype=int, name="intraday_momentum")

    session_mins = _session_minutes(df15.index)
    session_len = _session_length()
    tod_frac = np.clip(session_mins / session_len, 0.0, 1.0)

    for i in range(B_LAG_BARS + 1, len(df15)):
        if tod_frac[i] < B_TOD_FRAC_MIN or tod_frac[i] > B_TOD_FRAC_MAX:
            continue
        m = mom.iloc[i]
        if np.isnan(m):
            continue
        if m > 0:
            signals.iloc[i] = 1
        elif m < 0:
            signals.iloc[i] = -1

    log.info(
        "B/intraday_momentum: %d signals (%d long, %d short)",
        (signals != 0).sum(),
        (signals == 1).sum(),
        (signals == -1).sum(),
    )
    return signals


# ---------------------------------------------------------------------------
# Strategy C: Opening Range Breakout
# ---------------------------------------------------------------------------

def strategy_orb(df15: pd.DataFrame) -> pd.Series:
    """
    30-min (first 2 bars) opening range breakout.
    ORB high/low determined from the 09:30 and 09:45 bars.
    Entry signal at 10:00 bar if close confirms breakout.
    One trade per day direction.
    """
    signals = pd.Series(0, index=df15.index, dtype=int, name="orb")
    hhmm = _et_hhmm(df15.index)
    dates = _et_dates(df15.index)

    # Build per-day ORB range from first 2 bars (09:30, 09:45)
    orb_highs: dict = {}
    orb_lows: dict  = {}
    for i, (date, hm) in enumerate(zip(dates, hhmm)):
        if hm in (930, 945):
            h = float(df15["high"].iloc[i])
            l = float(df15["low"].iloc[i])
            orb_highs[date] = max(orb_highs.get(date, h), h)
            orb_lows[date] = min(orb_lows.get(date, l), l)

    traded_today: set = set()

    for i, (date, hm) in enumerate(zip(dates, hhmm)):
        if hm < C_SESSION_START or hm > C_SESSION_END:
            continue
        if date not in orb_highs or date not in orb_lows:
            continue

        orb_high = orb_highs[date]
        orb_low = orb_lows[date]

        if date in traded_today:
            continue

        close_i = float(df15["close"].iloc[i])
        if close_i > orb_high:
            signals.iloc[i] = 1
            traded_today.add(date)
        elif close_i < orb_low:
            signals.iloc[i] = -1
            traded_today.add(date)

    log.info(
        "C/orb: %d signals (%d long, %d short)",
        (signals != 0).sum(),
        (signals == 1).sum(),
        (signals == -1).sum(),
    )
    return signals


# ---------------------------------------------------------------------------
# Strategy D: Time-of-Day Baseline
# ---------------------------------------------------------------------------

def fit_tod_baseline(
    train_df: pd.DataFrame,
    h: int = H_BARS,
) -> dict:
    """
    Fit time-of-day bucket means from TRAINING DATA ONLY.
    Returns a dict: {bucket_index (0..25): mean_forward_return}

    bucket_index = (ET_minutes_since_open) // 15, clipped to [0, 25]
    """
    lr = np.log(train_df["close"] / train_df["close"].shift(1)).fillna(0.0)
    fwd_ret = np.log(
        train_df["close"].shift(-h) / train_df["close"]
    )  # NaN at session end — correct

    session_mins = _session_minutes(train_df.index)
    bucket = (session_mins // 15).clip(0, 25).astype(int)

    bucket_means: dict = {}
    for b in range(26):
        mask = bucket == b
        vals = fwd_ret.values[mask]
        vals = vals[np.isfinite(vals)]
        bucket_means[int(b)] = float(np.mean(vals)) if len(vals) > 0 else 0.0

    log.info("D/tod_baseline: fitted %d buckets on %d train bars", len(bucket_means), len(train_df))
    return bucket_means


def strategy_tod(
    df15: pd.DataFrame,
    bucket_means: dict,
) -> pd.Series:
    """
    Time-of-day baseline signals using pre-fitted bucket means.
    """
    signals = pd.Series(0, index=df15.index, dtype=int, name="tod_baseline")
    session_mins = _session_minutes(df15.index)
    bucket = (session_mins // 15).clip(0, 25).astype(int)

    hhmm = _et_hhmm(df15.index)
    for i in range(len(df15)):
        if hhmm[i] < A_SESSION_START or hhmm[i] > A_SESSION_END:
            continue
        b = int(bucket[i])
        m = bucket_means.get(b, 0.0)
        if m > TOD_EDGE_THRESH:
            signals.iloc[i] = 1
        elif m < -TOD_EDGE_THRESH:
            signals.iloc[i] = -1

    log.info(
        "D/tod_baseline: %d signals (%d long, %d short)",
        (signals != 0).sum(),
        (signals == 1).sum(),
        (signals == -1).sum(),
    )
    return signals


# ---------------------------------------------------------------------------
# Cash (flat) — trivial
# ---------------------------------------------------------------------------

def strategy_cash(df15: pd.DataFrame) -> pd.Series:
    """All-flat benchmark — no signals."""
    return pd.Series(0, index=df15.index, dtype=int, name="cash")

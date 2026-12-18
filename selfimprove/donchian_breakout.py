"""
selfimprove/donchian_breakout.py
================================
Donchian Channel Breakout strategy — no repaint, long-only.

Attribution
-----------
    Original PineScript (Revision 3) by @millerrh.
    Published on FMZ Quant by ChaoZhang.
    Source: https://github.com/fmzquant/strategies/blob/master/Donchian-Breakout-no-repaint.md

    The fmzquant/strategies repository has no explicit license file (checked
    2026-10-12, HTTP 404 on /LICENSE).  This file is a clean-room Python
    implementation of the Donchian channel breakout concept — a public-domain
    trading methodology originated by Richard Donchian in the 1960s — inspired
    by, but not copied from, the referenced PineScript source.

Rules extracted from the PineScript source
------------------------------------------
    Entry (long-only):
        Signal fires when bar's close > prior bar's upper Donchian channel
        (highest high of the last *period* bars, shifted by 1 for no-repaint).
        Optional: SMA trend filter must be rising.

    Exit:
        Trailing stop at the prior bar's lower Donchian channel (lowest low
        of the last *period* bars, shifted by 1).  No fixed take-profit —
        profits trail with the channel.

    Default parameters (from PineScript source):
        Upper channel period: 15
        Lower channel period: 15
        Trigger mode:         Close (not Wick — for no-repaint)
        MA filter:            SMA(5) on daily timeframe, rising

    MATS adaptations (documented, NOT silent changes):
        1. Intraday-only: positions flatten at 15:45 ET.  The original
           strategy is designed for multi-day trend following.
        2. MA filter uses SMA(50) on 15-min bars (~2 trading days) instead
           of SMA(5) on a separate daily timeframe (MATS is single-TF).
        3. Long-only (faithful to source).  A short variant would be a
           separate, explicitly logged trial.
        4. Session-time filtered: entry signals only 09:45–15:15 ET.
        5. Trailing stop uses the lower Donchian channel via the simulator's
           trailing_stop_prices parameter.  No fixed ATR TP.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frozen parameters (pre-registered before seeing OOS results)
# ---------------------------------------------------------------------------

DC_PERIOD_HIGH = 15     # upper channel lookback (bars)
DC_PERIOD_LOW  = 15     # lower channel lookback (bars)
MA_FILTER_PERIOD = 50   # SMA period for trend filter (~2 trading days)
USE_MA_FILTER  = True   # enable SMA trend filter by default

# Session limits (MATS convention)
SESSION_ENTRY_START = 945    # 09:45 ET
SESSION_ENTRY_END   = 1515   # 15:15 ET


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _et_hhmm(idx: pd.DatetimeIndex) -> np.ndarray:
    """Convert DatetimeIndex to Eastern Time HHMM integers."""
    et = idx.tz_convert("US/Eastern")
    return (et.hour * 100 + et.minute).to_numpy()


# ---------------------------------------------------------------------------
# Channel computation
# ---------------------------------------------------------------------------

def compute_donchian_channels(
    df15: pd.DataFrame,
    period_high: int = DC_PERIOD_HIGH,
    period_low: int = DC_PERIOD_LOW,
) -> tuple[pd.Series, pd.Series]:
    """
    Compute causal Donchian channels.

    Upper[t] = max(high[t-period .. t-1])   — shifted by 1 → no repaint
    Lower[t] = min(low[t-period .. t-1])    — shifted by 1 → no repaint

    Returns (dc_upper, dc_lower) as pd.Series aligned to df15.index.
    NaN for the first *period* bars.
    """
    dc_upper = df15["high"].rolling(period_high).max().shift(1)
    dc_lower = df15["low"].rolling(period_low).min().shift(1)
    return dc_upper, dc_lower


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def strategy_donchian_breakout(
    df15: pd.DataFrame,
    dc_upper: pd.Series,
    dc_lower: pd.Series,
    use_ma_filter: bool = USE_MA_FILTER,
    ma_period: int = MA_FILTER_PERIOD,
) -> tuple[pd.Series, np.ndarray]:
    """
    Generate Donchian breakout entry signals (long-only, no repaint).

    Entry: +1 when bar's close > prior bar's upper Donchian channel.
    Exit:  handled by the trade simulator using dc_lower as a trailing stop.

    Parameters
    ----------
    df15       : DataFrame with at least 'close', 'high', 'low' columns.
    dc_upper   : Pre-computed upper channel (already shifted for causality).
    dc_lower   : Pre-computed lower channel (already shifted for causality).
    use_ma_filter : If True, require SMA to be rising for long entries.
    ma_period  : SMA period for the trend filter.

    Returns
    -------
    signals        : Series of {0, +1} aligned to df15.index.
    trailing_stops : numpy array of lower channel values, aligned to df15.
    """
    signals = pd.Series(0, index=df15.index, dtype=int, name="donchian_breakout")
    hhmm = _et_hhmm(df15.index)

    close = df15["close"].values
    upper = dc_upper.values

    # Optional MA trend filter
    if use_ma_filter:
        ma = df15["close"].rolling(ma_period).mean()
        ma_rising = (ma > ma.shift(1)).values
    else:
        ma_rising = np.ones(len(df15), dtype=bool)

    for i in range(1, len(df15)):
        # Session filter
        if hhmm[i] < SESSION_ENTRY_START or hhmm[i] > SESSION_ENTRY_END:
            continue

        # Skip if channel not yet valid
        if np.isnan(upper[i]):
            continue

        # Entry: close breaks above upper channel (no-repaint, causal)
        if close[i] > upper[i]:
            if use_ma_filter and (i < ma_period or not ma_rising[i]):
                continue
            signals.iloc[i] = 1

    n_long = int((signals == 1).sum())
    log.info(
        "E/donchian_breakout: %d entry signals (%d long)",
        n_long, n_long,
    )

    return signals, dc_lower.values


def strategy_donchian_multiday(
    df15: pd.DataFrame,
    dc_upper: pd.Series,
    dc_lower: pd.Series,
    use_ma_filter: bool = USE_MA_FILTER,
    ma_period: int = MA_FILTER_PERIOD,
) -> tuple[pd.Series, np.ndarray]:
    """
    Generate Donchian multi-day trend-following entry signals (long-only, no repaint).

    Faithful to the source PineScript's multi-day trend-following intent:
    - Long entry when bar's close > prior bar's upper Donchian channel and SMA is rising.
    - Exits are NOT forced at 15:45 EOD; positions carry overnight across sessions.
    - Exits occur via trailing stop at lower Donchian channel or at test block boundary.
    - Realistic overnight gap risk is enforced during simulation (gap-down slippage).

    Parameters
    ----------
    df15          : DataFrame with 'close', 'high', 'low' columns.
    dc_upper      : Pre-computed upper channel (shifted 1 bar for no-repaint).
    dc_lower      : Pre-computed lower channel (shifted 1 bar for no-repaint).
    use_ma_filter : If True, require SMA to be rising.
    ma_period     : SMA period for trend filter.

    Returns
    -------
    signals        : Series of {0, +1} aligned to df15.index.
    trailing_stops : numpy array of lower channel values, aligned to df15.
    """
    signals = pd.Series(0, index=df15.index, dtype=int, name="donchian_multiday")
    hhmm = _et_hhmm(df15.index)

    close = df15["close"].values
    upper = dc_upper.values

    # Optional MA trend filter
    if use_ma_filter:
        ma = df15["close"].rolling(ma_period).mean()
        ma_rising = (ma > ma.shift(1)).values
    else:
        ma_rising = np.ones(len(df15), dtype=bool)

    for i in range(1, len(df15)):
        # Session filter: entries during regular session
        if hhmm[i] < SESSION_ENTRY_START or hhmm[i] > SESSION_ENTRY_END:
            continue

        # Skip if channel not yet valid
        if np.isnan(upper[i]):
            continue

        # Entry: close breaks above upper channel (no-repaint, causal)
        if close[i] > upper[i]:
            if use_ma_filter and (i < ma_period or not ma_rising[i]):
                continue
            signals.iloc[i] = 1

    n_long = int((signals == 1).sum())
    log.info(
        "E/donchian_multiday: %d entry signals (%d long)",
        n_long, n_long,
    )

    return signals, dc_lower.values


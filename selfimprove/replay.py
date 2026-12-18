"""
selfimprove/replay.py — Bar-by-bar replay engine.

Design:
- Model sees ONLY bars df.iloc[:t+1] at decision time t.
- Decision at bar close t → fill at open of bar t+1.
- Supports both Policy V (volatility-managed, daily rebalance) and
  Policy D (directional intraday, flat overnight).
- The engine is model-agnostic: takes a predict_fn callable.
- Deterministic: seeded via GLOBAL_SEED at construction.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .accounting import PositionTracker, Trade
from .config import (
    H_BARS, ATR_STOP_MULT, DIR_EDGE_THRESHOLD, MAX_LEVERAGE_CAP,
    VOL_TARGET_ANNUAL, COST_BPS_PER_SIDE, GLOBAL_SEED,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

PredictFn = Callable[[pd.DataFrame], np.ndarray]
"""
Function signature: predict_fn(df_up_to_t) → scalar or 1-D array.
For the volatility head: returns predicted realized vol (float).
For the direction head:  returns predicted probability (float in [0,1]).
"""


# ---------------------------------------------------------------------------
# Replay engine
# ---------------------------------------------------------------------------

class ReplayEngine:
    """
    Bar-by-bar replay over a pre-loaded feature DataFrame.

    Parameters
    ----------
    df          : full feature + label DataFrame, ordered by time
    symbol      : ticker
    mode        : 'vol' (Policy V) or 'dir' (Policy D)
    predict_fn  : callable — receives df.iloc[:t+1], returns prediction
    cost_bps    : per-side cost in bps
    seed        : RNG seed for determinism
    """

    def __init__(
        self,
        df:         pd.DataFrame,
        symbol:     str,
        mode:       str,
        predict_fn: PredictFn,
        cost_bps:   float,
        seed:       int = GLOBAL_SEED,
    ) -> None:
        assert mode in ("vol", "dir"), f"mode must be 'vol' or 'dir', got {mode}"
        self.df         = df.copy()
        self.symbol     = symbol
        self.mode       = mode
        self.predict_fn = predict_fn
        self.cost_bps   = cost_bps
        self.rng        = np.random.default_rng(seed)

        self._tracker   = PositionTracker(symbol, cost_bps)
        self._equity_log: list[tuple[pd.Timestamp, float]] = []
        self._vol_positions: list[dict]  = []   # Policy V daily rebalances
        self._predictions:   list[float] = []
        self._bar_returns:   list[float] = []   # bar-level log-returns for equity curve

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Run the full replay.  Returns a results dict with:
          trades      : list[Trade]
          bar_returns : list[float]  — per-bar log-returns (for Sharpe calc)
          equity_curve: pd.Series
        """
        df  = self.df
        n   = len(df)

        if self.mode == "vol":
            return self._run_policy_v(df, n)
        else:
            return self._run_policy_d(df, n)

    # ------------------------------------------------------------------
    # Policy V — volatility-managed index (daily rebalance)
    # ------------------------------------------------------------------

    def _run_policy_v(self, df: pd.DataFrame, n: int) -> dict:
        """
        Once per day at the open: compute predicted vol, set exposure.
        Held close-to-close, overnight allowed.  Rebalanced daily.
        """
        bar_returns: list[float] = []
        et_dates = df.index.tz_convert("US/Eastern").date

        # Pre-compute unique session days in chronological order
        session_days = list(dict.fromkeys(et_dates))   # preserves order, deduplicates

        for day in session_days:
            day_mask  = np.array(et_dates) == day
            day_iloc  = np.where(day_mask)[0]
            if len(day_iloc) == 0:
                continue

            first_t = day_iloc[0]
            # Decision: predict vol using data up to (and including) previous bar
            history_end = first_t   # bars 0 … first_t-1 are visible
            if history_end < 2:
                bar_returns.extend([0.0] * len(day_iloc))
                continue

            hist_df  = df.iloc[:history_end]
            pred_vol = float(self.predict_fn(hist_df))

            # Annualized predicted vol
            # rvol is per-bar std of log-returns; annualize by sqrt(bars/year)
            bars_per_year = 252 * 26
            pred_vol_ann  = max(pred_vol * np.sqrt(bars_per_year), 1e-6)

            exposure = float(np.clip(
                VOL_TARGET_ANNUAL / pred_vol_ann,
                0.0, MAX_LEVERAGE_CAP
            ))

            # Apply exposure: day's returns = exposure × bar log-returns
            for t in day_iloc:
                if t + 1 >= n:
                    break
                bar_lr = np.log(df["close"].iloc[t + 1] / df["close"].iloc[t])
                cost   = 0.0
                if t == day_iloc[0]:   # rebalance cost at day open
                    cost = self.cost_bps * 1e-4
                bar_returns.append(exposure * bar_lr - cost)

        return {
            "trades":       [],           # Policy V has no discrete trades
            "bar_returns":  bar_returns,
            "equity_curve": _cum_eq(bar_returns, df.index[:len(bar_returns)]),
        }

    # ------------------------------------------------------------------
    # Policy D — directional intraday
    # ------------------------------------------------------------------

    def _run_policy_d(self, df: pd.DataFrame, n: int) -> dict:
        """
        Enter at t+1 open when |predicted edge| > DIR_EDGE_THRESHOLD.
        Exit at horizon H_BARS or session end or ATR-stop.
        Flat overnight.
        """
        from .config import SESSION_END_ET

        tracker = self._tracker
        et      = df.index.tz_convert("US/Eastern")
        eod_hm  = SESSION_END_ET[0] * 100 + SESSION_END_ET[1]  # 1600

        bar_returns: list[float] = []

        for t in range(n - 1):
            row = df.iloc[t]
            atr = row.get("atr14", 0.001)

            # --- Force-close at session end ---
            hm_now = et[t].hour * 100 + et[t].minute
            if tracker.in_position and hm_now >= eod_hm:
                fill = df["open"].iloc[t + 1] if t + 1 < n else row["close"]
                trade = tracker.exit(t + 1, df.index[t + 1] if t + 1 < n else df.index[t],
                                     fill, reason="eod")
                if trade:
                    bar_returns.append(trade.net_ret_1x)
                continue

            # --- Check ATR-stop on existing position ---
            if tracker.in_position:
                if tracker.check_stop(row["close"]):
                    fill = df["open"].iloc[t + 1] if t + 1 < n else row["close"]
                    trade = tracker.exit(t + 1, df.index[t + 1] if t + 1 < n else df.index[t],
                                         fill, reason="stop")
                    if trade:
                        bar_returns.append(trade.net_ret_1x)
                    continue

            # --- Check horizon exit ---
            if tracker.in_position:
                pos_bars = t - tracker._pos.bar_enter  # type: ignore[union-attr]
                if pos_bars >= H_BARS:
                    fill = df["open"].iloc[t + 1] if t + 1 < n else row["close"]
                    trade = tracker.exit(t + 1, df.index[t + 1] if t + 1 < n else df.index[t],
                                         fill, reason="horizon")
                    if trade:
                        bar_returns.append(trade.net_ret_1x)
                    continue

            # --- Entry signal (only if flat, not killed, not near EOD) ---
            if not tracker.in_position and not tracker.killed:
                bars_to_eod = _bars_to_eod(t, et, eod_hm)
                if bars_to_eod < H_BARS + 1:
                    continue   # not enough session left

                hist_df  = df.iloc[:t + 1]
                prob     = float(self.predict_fn(hist_df))
                direction = 0
                if prob > DIR_EDGE_THRESHOLD:
                    direction = 1
                elif prob < (1.0 - DIR_EDGE_THRESHOLD):
                    direction = -1

                if direction != 0 and t + 1 < n:
                    fill_price = df["open"].iloc[t + 1]
                    tracker.enter(t + 1, df.index[t + 1], direction, fill_price, atr)

        # Close any remaining position at end
        if tracker.in_position and n >= 2:
            fill = df["close"].iloc[-1]
            trade = tracker.exit(n - 1, df.index[-1], fill, reason="end_of_data")
            if trade:
                bar_returns.append(trade.net_ret_1x)

        trades = tracker.trades
        return {
            "trades":       trades,
            "bar_returns":  bar_returns,
            "equity_curve": _cum_eq(bar_returns, [t.ts_exit for t in trades if t.ts_exit]),
        }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _bars_to_eod(t: int, et: pd.DatetimeIndex, eod_hm: int) -> int:
    """Count bars from t until session end (same date)."""
    today = et[t].date()
    count = 0
    for i in range(t, len(et)):
        if et[i].date() != today:
            break
        hm = et[i].hour * 100 + et[i].minute
        if hm >= eod_hm:
            break
        count += 1
    return count


def _cum_eq(returns: list[float], timestamps) -> pd.Series:
    """Build a normalized equity curve from a list of log-returns."""
    if not returns:
        return pd.Series(dtype=float)
    eq = np.exp(np.cumsum(returns))
    idx = list(timestamps)[:len(returns)]
    return pd.Series(eq, index=idx[:len(eq)])


# ---------------------------------------------------------------------------
# Buy-and-hold benchmark
# ---------------------------------------------------------------------------

def buy_and_hold_returns(df: pd.DataFrame, symbol: str) -> pd.Series:
    """
    Simple buy-and-hold: long the index every regular-session bar.
    Returns a Series of per-bar log-returns (no costs).
    """
    lr = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    return lr


# ---------------------------------------------------------------------------
# Trailing-vol-targeted benchmark (Policy V with trailing vol, no model)
# ---------------------------------------------------------------------------

def trailing_vol_policy(
    df:      pd.DataFrame,
    symbol:  str,
    rvol_col: str = "rvol_26",
) -> pd.Series:
    """
    Trailing vol-targeted exposure using the pre-computed rvol_26 column.
    Used as the Phase 1 anchor for Policy V.
    """
    bars_per_year = 252 * 26
    cost_bps = COST_BPS_PER_SIDE.get(symbol, 1.5)
    cost_frac = cost_bps * 1e-4

    trailing_vol_ann = df[rvol_col].shift(1) * np.sqrt(bars_per_year)
    exposure = (VOL_TARGET_ANNUAL / trailing_vol_ann.replace(0, np.nan)).clip(0, MAX_LEVERAGE_CAP)

    bar_lr   = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    weighted = (exposure.shift(1).fillna(1.0) * bar_lr) - cost_frac
    return weighted

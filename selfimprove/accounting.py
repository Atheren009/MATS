"""
selfimprove/accounting.py — Fill model, PnL tracking, drawdown kill-switch.

Fill rule (pre-registered):
    Decision at bar close t  →  fill at open of bar t+1
    Cost = COST_BPS_PER_SIDE × 1e-4 × price, per side (entry + exit)
    Shorting allowed, no borrow cost (stated assumption).

R-multiple accounting:
    All returns expressed as log-returns on notional, then scaled to
    R-multiples for pooled statistics.  Never summed fixed-share dollars.

Drawdown kill-switch:
    10% drawdown from rolling peak → flatten immediately, stay flat
    until the next WF block boundary.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    COST_BPS_PER_SIDE, COST_MULTIPLIERS, DD_KILL_PCT, RISK_FRACTION,
    ATR_STOP_MULT, H_BARS,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    bar_enter:    int             # iloc of entry bar
    ts_enter:     pd.Timestamp
    direction:    int             # +1 long, -1 short
    price_enter:  float
    atr_enter:    float
    bar_exit:     Optional[int]   = None
    ts_exit:      Optional[pd.Timestamp] = None
    price_exit:   float           = 0.0
    exit_reason:  str             = ""
    gross_ret:    float           = 0.0   # log-return, no costs
    net_ret_0x:   float           = 0.0
    net_ret_1x:   float           = 0.0
    net_ret_2x:   float           = 0.0


# ---------------------------------------------------------------------------
# Position tracker (used inside the replay engine)
# ---------------------------------------------------------------------------

class PositionTracker:
    """
    Tracks a single open position and accumulates the trade log.

    Parameters
    ----------
    symbol      : str
    cost_bps    : per-side cost in basis points (from config)
    dd_kill_pct : drawdown fraction that triggers the kill-switch
    """

    def __init__(
        self,
        symbol: str,
        cost_bps: float,
        dd_kill_pct: float = DD_KILL_PCT,
    ) -> None:
        self.symbol      = symbol
        self.cost_bps    = cost_bps
        self.dd_kill_pct = dd_kill_pct

        self._pos:    Optional[Trade] = None
        self._trades: list[Trade]     = []
        self._equity  = 1.0            # normalized, starts at 1
        self._peak    = 1.0
        self._killed  = False

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def in_position(self) -> bool:
        return self._pos is not None

    @property
    def killed(self) -> bool:
        return self._killed

    def reset_kill(self) -> None:
        """Re-enable trading (called at next WF block boundary)."""
        self._killed = False
        log.info("%s: kill-switch reset", self.symbol)

    def enter(
        self,
        bar_iloc: int,
        ts: pd.Timestamp,
        direction: int,
        fill_price: float,
        atr: float,
    ) -> None:
        """Open a new position."""
        if self._killed:
            return
        if self._pos is not None:
            log.warning("%s: enter() called with open position — ignoring", self.symbol)
            return
        self._pos = Trade(
            bar_enter   = bar_iloc,
            ts_enter    = ts,
            direction   = direction,
            price_enter = fill_price,
            atr_enter   = atr,
        )

    def exit(
        self,
        bar_iloc: int,
        ts: pd.Timestamp,
        fill_price: float,
        reason: str = "horizon",
    ) -> Optional[Trade]:
        """Close the current position.  Returns the completed Trade or None."""
        if self._pos is None:
            return None

        t = self._pos
        t.bar_exit   = bar_iloc
        t.ts_exit    = ts
        t.price_exit = fill_price
        t.exit_reason = reason

        # Gross log-return
        t.gross_ret = t.direction * np.log(fill_price / t.price_enter)

        # Net returns at each cost multiplier
        cost_frac = self.cost_bps * 1e-4   # bps → fraction
        for mult in COST_MULTIPLIERS:
            cost_total = 2 * mult * cost_frac   # entry + exit
            net = t.gross_ret - cost_total
            setattr(t, f"net_ret_{mult}x", net)

        self._trades.append(t)
        self._pos = None

        # Update equity (using 1x costs for kill-switch)
        self._equity *= np.exp(t.net_ret_1x)
        self._peak    = max(self._peak, self._equity)
        dd            = (self._peak - self._equity) / self._peak
        if dd >= self.dd_kill_pct:
            log.warning(
                "%s: KILL-SWITCH triggered — DD=%.1f%%", self.symbol, dd * 100
            )
            self._killed = True

        return t

    def check_stop(
        self,
        current_price: float,
        stop_mult: float = ATR_STOP_MULT,
    ) -> bool:
        """Return True if current price hits the ATR-stop."""
        if self._pos is None:
            return False
        stop_dist = stop_mult * self._pos.atr_enter
        if self._pos.direction == 1:
            return current_price <= self._pos.price_enter - stop_dist
        else:
            return current_price >= self._pos.price_enter + stop_dist

    @property
    def trades(self) -> list[Trade]:
        return list(self._trades)

    def equity_curve(self) -> pd.Series:
        """Normalized equity curve from completed trades (1x costs)."""
        if not self._trades:
            return pd.Series(dtype=float)
        ts    = [t.ts_exit for t in self._trades]
        rets  = [t.net_ret_1x for t in self._trades]
        eq    = np.exp(np.cumsum(rets))
        return pd.Series(eq, index=ts)


# ---------------------------------------------------------------------------
# Vectorized PnL calculation (independent, for test_accounting)
# ---------------------------------------------------------------------------

def vectorized_pnl(
    entries: pd.DataFrame,
    symbol: str,
) -> pd.Series:
    """
    Independent, vectorized PnL calculation.  Used to cross-check the
    bar-by-bar replay PnL in the accounting test.

    Parameters
    ----------
    entries : DataFrame with columns:
        ts_enter, ts_exit, direction, price_enter, price_exit
    symbol  : used for cost lookup

    Returns a Series of net_ret_1x indexed by ts_exit.
    """
    cost_bps  = COST_BPS_PER_SIDE.get(symbol, 1.5)
    cost_frac = cost_bps * 1e-4

    gross  = entries["direction"] * np.log(
        entries["price_exit"] / entries["price_enter"]
    )
    net_1x = gross - 2 * cost_frac
    return pd.Series(net_1x.values, index=entries["ts_exit"].values, name="net_ret_1x")


# ---------------------------------------------------------------------------
# Portfolio-level statistics helper
# ---------------------------------------------------------------------------

def trade_stats(trades: list[Trade], cost_mult: int = 1) -> dict:
    """Compute summary statistics for a list of trades at a given cost multiplier."""
    if not trades:
        return {"n": 0, "sharpe": np.nan, "max_dd": np.nan, "cagr": np.nan}

    attr = f"net_ret_{cost_mult}x"
    rets = np.array([getattr(t, attr) for t in trades])
    n    = len(rets)

    if n < 2 or rets.std() == 0:
        return {"n": n, "sharpe": np.nan, "max_dd": np.nan, "cagr": np.nan}

    # Sharpe (annualized, assuming 15-min frequency but trades are sparse)
    sr = rets.mean() / rets.std() * np.sqrt(252 * 26)

    # Max drawdown on cumulative log-returns
    cum   = np.cumsum(rets)
    peak  = np.maximum.accumulate(cum)
    dd    = peak - cum
    max_dd = float(dd.max())

    # CAGR proxy (log-return sum → annualize)
    years  = n / (252 * 26)   # rough — trades are sparse
    if years > 0:
        cagr = (np.exp(rets.sum()) ** (1 / years)) - 1
    else:
        cagr = np.nan

    return {"n": n, "sharpe": round(sr, 3), "max_dd": round(max_dd, 4),
            "cagr": round(cagr, 4)}

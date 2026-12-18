"""
Phase 0 Test 4: Accounting

Verify that the replay PnL equals an independent vectorized calculation
on a small hand-checkable series.

Hand-checkable case (3 trades, known prices):
    Trade 1: long, enter 100, exit 101 → log(101/100) = 0.00995...
    Trade 2: short, enter 102, exit 101 → log(102/101) × (-1) = ... wait
              short profit: log(102/101) = 0.00990...
    Trade 3: long, enter 99, exit 100 → log(100/99) = 0.01005...
    Cost 1x per trade = 2 × 1.5e-4 = 3e-4

Then: replay_pnl must match vectorized_pnl entry-by-entry within 1e-10.
"""
import numpy as np
import pandas as pd
import pytest

from selfimprove.accounting import PositionTracker, vectorized_pnl, Trade


COST_BPS = 1.5
SYMBOL   = "SPY"


def _make_trade(
    direction:    int,
    price_enter:  float,
    price_exit:   float,
    ts_enter:     pd.Timestamp,
    ts_exit:      pd.Timestamp,
    atr:          float = 0.5,
    bar_enter:    int   = 0,
    bar_exit:     int   = 6,
) -> Trade:
    """Helper: build a completed Trade and compute its PnL."""
    t = Trade(
        bar_enter   = bar_enter,
        ts_enter    = ts_enter,
        direction   = direction,
        price_enter = price_enter,
        atr_enter   = atr,
        bar_exit    = bar_exit,
        ts_exit     = ts_exit,
        price_exit  = price_exit,
        exit_reason = "horizon",
    )
    # Manually compute what accounting.py should produce
    gross = direction * np.log(price_exit / price_enter)
    t.gross_ret    = gross
    t.net_ret_0x   = gross
    t.net_ret_1x   = gross - 2 * COST_BPS * 1e-4
    t.net_ret_2x   = gross - 4 * COST_BPS * 1e-4
    return t


def test_single_long_trade():
    """Single long trade: PnL must equal log(exit/enter) - 2*cost."""
    ts0 = pd.Timestamp("2025-01-02 15:00", tz="UTC")
    ts1 = pd.Timestamp("2025-01-02 16:00", tz="UTC")

    tracker = PositionTracker(SYMBOL, COST_BPS)
    tracker.enter(0, ts0, direction=1, fill_price=100.0, atr=0.5)
    trade = tracker.exit(6, ts1, fill_price=101.0, reason="horizon")

    assert trade is not None
    expected_gross = np.log(101.0 / 100.0)
    expected_net   = expected_gross - 2 * COST_BPS * 1e-4

    assert abs(trade.gross_ret  - expected_gross) < 1e-12, (
        f"Gross PnL wrong: got {trade.gross_ret}, expected {expected_gross}"
    )
    assert abs(trade.net_ret_1x - expected_net) < 1e-12, (
        f"Net PnL (1x cost) wrong: got {trade.net_ret_1x}, expected {expected_net}"
    )


def test_single_short_trade():
    """Single short trade: direction=-1."""
    ts0 = pd.Timestamp("2025-01-02 15:00", tz="UTC")
    ts1 = pd.Timestamp("2025-01-02 16:00", tz="UTC")

    tracker = PositionTracker(SYMBOL, COST_BPS)
    tracker.enter(0, ts0, direction=-1, fill_price=102.0, atr=0.5)
    trade = tracker.exit(6, ts1, fill_price=101.0, reason="horizon")

    expected_gross = -1 * np.log(101.0 / 102.0)   # positive (short profit)
    expected_net   = expected_gross - 2 * COST_BPS * 1e-4

    assert abs(trade.gross_ret  - expected_gross) < 1e-12
    assert abs(trade.net_ret_1x - expected_net)   < 1e-12


def test_replay_matches_vectorized():
    """
    Replay PositionTracker PnL must match the independent vectorized_pnl()
    calculation on the same set of trades.
    """
    base = pd.Timestamp("2025-01-02 14:30", tz="UTC")

    # 3 known trades
    scenarios = [
        (1,  100.0, 101.0),   # long profit
        (-1, 102.0, 101.0),   # short profit
        (1,   99.0, 100.0),   # long profit
    ]

    tracker = PositionTracker(SYMBOL, COST_BPS)
    for i, (direction, enter, exit_) in enumerate(scenarios):
        ts0 = base + pd.Timedelta(hours=i * 2)
        ts1 = base + pd.Timedelta(hours=i * 2 + 1, minutes=30)
        tracker.enter(i * 10, ts0, direction, enter, atr=0.3)
        tracker.exit(i * 10 + 6, ts1, exit_, reason="horizon")

    replay_trades = tracker.trades
    assert len(replay_trades) == 3

    # Build entries DataFrame for vectorized calculation
    entries = pd.DataFrame({
        "ts_enter":    [t.ts_enter    for t in replay_trades],
        "ts_exit":     [t.ts_exit     for t in replay_trades],
        "direction":   [t.direction   for t in replay_trades],
        "price_enter": [t.price_enter for t in replay_trades],
        "price_exit":  [t.price_exit  for t in replay_trades],
    })
    vec_pnl = vectorized_pnl(entries, SYMBOL)

    for i, trade in enumerate(replay_trades):
        replay_net = trade.net_ret_1x
        vec_net    = vec_pnl.iloc[i]
        assert abs(replay_net - vec_net) < 1e-10, (
            f"Trade {i}: replay={replay_net:.8f}, vectorized={vec_net:.8f} — mismatch"
        )


def test_cost_multipliers_consistent():
    """net_ret_2x must be exactly net_ret_1x - 2*cost_frac."""
    ts0 = pd.Timestamp("2025-01-02 15:00", tz="UTC")
    ts1 = pd.Timestamp("2025-01-02 16:30", tz="UTC")

    tracker = PositionTracker(SYMBOL, COST_BPS)
    tracker.enter(0, ts0, 1, 200.0, atr=1.0)
    trade = tracker.exit(6, ts1, 201.0, "horizon")

    cost_frac = COST_BPS * 1e-4
    expected_diff = 2 * cost_frac   # 1x vs 0x: 1 round-trip more

    assert abs((trade.net_ret_0x - trade.net_ret_1x) - 2 * cost_frac) < 1e-12
    assert abs((trade.net_ret_1x - trade.net_ret_2x) - 2 * cost_frac) < 1e-12


def test_drawdown_kill_switch():
    """Entering positions after kill-switch should be silently ignored."""
    ts0 = pd.Timestamp("2025-01-02 15:00", tz="UTC")
    tracker = PositionTracker(SYMBOL, COST_BPS, dd_kill_pct=0.001)   # 0.1% → easy to trigger

    # Trade 1: large loss to trigger kill-switch
    tracker.enter(0, ts0, 1, 100.0, atr=0.5)
    trade1 = tracker.exit(6, ts0 + pd.Timedelta(hours=1), 80.0, "horizon")  # -22% loss
    assert tracker.killed, "Kill-switch should have triggered after large loss"

    # Attempt trade 2: should be silently ignored
    ts1 = ts0 + pd.Timedelta(hours=2)
    tracker.enter(7, ts1, 1, 80.0, atr=0.5)
    assert not tracker.in_position, (
        "Position was opened after kill-switch — should be blocked"
    )

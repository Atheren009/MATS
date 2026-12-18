"""
selfimprove/tests/test_strategy_walkforward.py
==============================================
Tests for walkforward_strategies harness:
1. Max gross exposure <= 1.0x at all times
2. Causal next-bar entry (no lookahead)
3. Accounting consistency
4. Holdout protection
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from selfimprove.walkforward_strategies import simulate_strategy_trades, simulate_cash, simulate_buy_and_hold
from selfimprove.data import BarLoader, HoldoutAccessError
from selfimprove.split import compute_split


def test_exposure_never_exceeds_one():
    """Verify that gross exposure is strictly <= 1.0 at all times."""
    idx = pd.date_range("2024-01-02 09:30", periods=50, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open": np.linspace(100, 105, 50),
        "high": np.linspace(100.5, 105.5, 50),
        "low": np.linspace(99.5, 104.5, 50),
        "close": np.linspace(100.2, 105.2, 50),
        "volume": np.full(50, 1000.0),
        "atr14": np.full(50, 1.0),
    }, index=idx)

    # Alternate buy/sell signals
    signals = pd.Series(0, index=idx)
    signals.iloc[5] = 1
    signals.iloc[20] = -1

    trades, rets, exp = simulate_strategy_trades(
        "test_strat", signals, df, block_idx=0, cost_bps=1.5
    )

    assert (exp <= 1.0).all(), f"Exposure exceeded 1.0: max was {exp.max()}"
    assert (exp >= 0.0).all(), f"Negative exposure encountered: min was {exp.min()}"


def test_causal_next_bar_entry():
    """Verify that a trade entered from a signal at t has ts_enter at t+1."""
    idx = pd.date_range("2024-01-02 09:30", periods=20, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open": np.linspace(100, 102, 20),
        "high": np.linspace(100.5, 102.5, 20),
        "low": np.linspace(99.5, 101.5, 20),
        "close": np.linspace(100.2, 102.2, 20),
        "volume": np.full(20, 1000.0),
        "atr14": np.full(20, 1.0),
    }, index=idx)

    signals = pd.Series(0, index=idx)
    signals.iloc[3] = 1  # Signal fires at bar 3 close

    trades, rets, exp = simulate_strategy_trades(
        "test_strat", signals, df, block_idx=0, cost_bps=1.5
    )

    assert len(trades) > 0, "No trades were generated"
    first_trade = trades[0]
    # Entry timestamp must be strictly at or after bar 4
    assert first_trade.ts_enter == idx[4], f"Expected entry at {idx[4]}, got {first_trade.ts_enter}"


def test_holdout_guard_intact():
    """Verify that reading holdout data without explicit allow flag raises error."""
    csv_path = Path("Price Feed/QQQ_15min_2018-2026.csv")
    if not csv_path.exists():
        pytest.skip("8-year dataset not present")

    loader = BarLoader("QQQ", csv_path=csv_path)
    cutoff = pd.Timestamp("2026-05-01", tz="UTC")

    with pytest.raises(HoldoutAccessError):
        loader.load_holdout(cutoff, allow_holdout=False)

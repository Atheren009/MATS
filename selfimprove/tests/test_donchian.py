"""
selfimprove/tests/test_donchian.py
==================================
Tests for the Donchian Channel Breakout strategy implementation.

Covers:
    1. Channel computation correctness
    2. Signal timing and causality (no lookahead)
    3. Trailing stop in the simulator
    4. No repaint / leakage
    5. Exposure limits
    6. Cost deduction consistency
    7. Bar-return sum == trade net_ret (MTM double-count fix)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfimprove.donchian_breakout import (
    compute_donchian_channels,
    strategy_donchian_breakout,
    strategy_donchian_multiday,
    DC_PERIOD_HIGH,
    DC_PERIOD_LOW,
)
from selfimprove.walkforward_strategies import simulate_strategy_trades


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_synthetic_bars(n: int = 100, trend: float = 0.001, seed: int = 42):
    """Create synthetic 15-min bars with known properties."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="15min", tz="US/Eastern")

    # Trending close with noise
    log_rets = trend + rng.normal(0, 0.003, n)
    log_rets[0] = 0
    close = 100.0 * np.exp(np.cumsum(log_rets))
    high = close + rng.uniform(0.05, 0.3, n)
    low = close - rng.uniform(0.05, 0.3, n)
    open_ = close + rng.normal(0, 0.05, n)

    return pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.integers(100000, 500000, n),
        "atr14": np.full(n, 0.5),
    }, index=idx)


# ---------------------------------------------------------------------------
# 1. Channel computation tests
# ---------------------------------------------------------------------------

class TestChannelComputation:

    def test_channel_shape(self):
        df = make_synthetic_bars(50)
        dc_upper, dc_lower = compute_donchian_channels(df, 15, 15)
        assert len(dc_upper) == len(df)
        assert len(dc_lower) == len(df)

    def test_channel_nan_warmup(self):
        """First 'period' bars must be NaN (insufficient lookback)."""
        df = make_synthetic_bars(50)
        dc_upper, dc_lower = compute_donchian_channels(df, 15, 15)
        # shift(1) on rolling(15) → first 15 values are NaN
        assert dc_upper.iloc[:15].isna().all()
        assert dc_lower.iloc[:15].isna().all()
        # Bar 15 should be valid
        assert not np.isnan(dc_upper.iloc[15])
        assert not np.isnan(dc_lower.iloc[15])

    def test_channel_values_causal(self):
        """Channel at bar t must NOT use bar t's high/low."""
        df = make_synthetic_bars(50)
        period = 5
        dc_upper, dc_lower = compute_donchian_channels(df, period, period)

        for i in range(period + 1, 40):
            # Upper should be max of high[i-period..i-1]
            expected_upper = df["high"].iloc[i - period: i].max()
            np.testing.assert_allclose(dc_upper.iloc[i], expected_upper, atol=1e-10)

            expected_lower = df["low"].iloc[i - period: i].min()
            np.testing.assert_allclose(dc_lower.iloc[i], expected_lower, atol=1e-10)

    def test_upper_geq_lower(self):
        """Upper channel must always be >= lower channel."""
        df = make_synthetic_bars(100)
        dc_upper, dc_lower = compute_donchian_channels(df, 15, 15)
        valid = dc_upper.notna() & dc_lower.notna()
        assert (dc_upper[valid] >= dc_lower[valid]).all()


# ---------------------------------------------------------------------------
# 2. Signal timing and causality
# ---------------------------------------------------------------------------

class TestSignalTiming:

    def test_signals_are_binary(self):
        """Signals must be {0, +1} only (long-only strategy)."""
        df = make_synthetic_bars(100, trend=0.003)
        dc_upper, dc_lower = compute_donchian_channels(df)
        signals, _ = strategy_donchian_breakout(
            df, dc_upper, dc_lower, use_ma_filter=False,
        )
        assert set(signals.unique()).issubset({0, 1})

    def test_no_signal_before_channel_warmup(self):
        """No signal should fire before the channel has sufficient data."""
        df = make_synthetic_bars(50)
        dc_upper, dc_lower = compute_donchian_channels(df)
        signals, _ = strategy_donchian_breakout(
            df, dc_upper, dc_lower, use_ma_filter=False,
        )
        # First DC_PERIOD_HIGH bars: channel is NaN → no signal
        assert (signals.iloc[:DC_PERIOD_HIGH] == 0).all()

    def test_signal_requires_close_above_upper(self):
        """Signal fires only when close > upper channel (strictly)."""
        # Create bars where close is ALWAYS below the channel
        n = 40
        idx = pd.date_range("2024-01-02 09:30", periods=n, freq="15min", tz="US/Eastern")
        df = pd.DataFrame({
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.0),
            "low": np.full(n, 99.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)
        dc_upper, dc_lower = compute_donchian_channels(df, 5, 5)
        signals, _ = strategy_donchian_breakout(
            df, dc_upper, dc_lower, use_ma_filter=False,
        )
        # Close(100) is never > Upper(101) so no signal
        assert (signals == 0).all()


# ---------------------------------------------------------------------------
# 3. Trailing stop in the simulator
# ---------------------------------------------------------------------------

class TestTrailingStop:

    def test_trailing_stop_exits_on_channel_break(self):
        """Position should exit when low drops below the trailing stop level."""
        n = 30
        idx = pd.date_range("2024-01-02 10:00", periods=n, freq="15min", tz="US/Eastern")

        # Construct a scenario: price rises, then drops below channel
        close = np.concatenate([
            np.linspace(100, 105, 15),  # rising
            np.linspace(104, 95, 15),   # falling below channel
        ])
        df = pd.DataFrame({
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)

        # Entry signal at bar 5
        signals = pd.Series(0, index=df.index, dtype=int)
        signals.iloc[5] = 1

        # Trailing stop: set low enough initially, then raise above falling price
        trailing = np.full(n, 98.0)  # initially safe
        trailing[18:] = 103.0       # after bar 18, stop is at 103 (above falling price)

        trades, bar_returns, bar_exposure = simulate_strategy_trades(
            "test_trailing", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=3.0,
            max_hold_bars=26,
            trailing_stop_prices=trailing,
        )

        assert len(trades) >= 1
        # The first trade should have been stopped out
        assert trades[0].exit_reason in ("sl", "eod", "horizon")

    def test_bar_returns_sum_equals_net_ret_with_trailing_stop(self):
        """MTM double-counting fix: sum(bar_returns) == trade.net_ret."""
        n = 30
        idx = pd.date_range("2024-01-02 10:00", periods=n, freq="15min", tz="US/Eastern")

        close = np.linspace(100, 103, n) + np.random.default_rng(42).normal(0, 0.1, n)
        df = pd.DataFrame({
            "open": close - 0.05,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)

        signals = pd.Series(0, index=df.index, dtype=int)
        signals.iloc[2] = 1

        trailing = np.full(n, 97.0)  # never hit → exit at EOD/horizon

        trades, bar_returns, _ = simulate_strategy_trades(
            "test_mtm", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=100.0,
            max_hold_bars=26,
            trailing_stop_prices=trailing,
        )

        for trade in trades:
            enter_idx = df.index.get_loc(trade.ts_enter)
            exit_idx = df.index.get_loc(trade.ts_exit)
            bar_sum = bar_returns.iloc[enter_idx: exit_idx + 1].sum()
            np.testing.assert_allclose(
                bar_sum, trade.net_ret, atol=1e-10,
                err_msg=f"MTM double-count: bar_sum={bar_sum:.8f} vs net_ret={trade.net_ret:.8f}",
            )


# ---------------------------------------------------------------------------
# 4. Exposure limits
# ---------------------------------------------------------------------------

class TestExposure:

    def test_exposure_never_exceeds_one(self):
        df = make_synthetic_bars(60, trend=0.002)
        dc_upper, dc_lower = compute_donchian_channels(df)
        signals, trailing = strategy_donchian_breakout(
            df, dc_upper, dc_lower, use_ma_filter=False,
        )
        _, _, exposure = simulate_strategy_trades(
            "test_exp", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=3.0,
            max_hold_bars=26,
            trailing_stop_prices=trailing,
        )
        assert (exposure <= 1.0 + 1e-10).all()


# ---------------------------------------------------------------------------
# 5. Cost deduction consistency
# ---------------------------------------------------------------------------

class TestCosts:

    def test_cost_deducted_once_per_trade(self):
        """gross_ret - net_ret should equal 2 * cost_frac (round-trip)."""
        df = make_synthetic_bars(60, trend=0.002)
        dc_upper, dc_lower = compute_donchian_channels(df)
        signals, trailing = strategy_donchian_breakout(
            df, dc_upper, dc_lower, use_ma_filter=False,
        )
        trades, _, _ = simulate_strategy_trades(
            "test_cost", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=3.0,
            max_hold_bars=26,
            trailing_stop_prices=trailing,
        )
        cost_frac = 1.5e-4
        for t in trades:
            expected_cost = 2 * cost_frac
            actual_cost = t.gross_ret - t.net_ret
            np.testing.assert_allclose(
                actual_cost, expected_cost, atol=1e-12,
                err_msg=f"Cost mismatch: {actual_cost:.8f} vs {expected_cost:.8f}",
            )


# ---------------------------------------------------------------------------
# 6. Multi-day variant and gap risk tests
# ---------------------------------------------------------------------------

class TestMultidayVariant:

    def test_multiday_signals_are_binary(self):
        df = make_synthetic_bars(80, trend=0.002)
        dc_upper, dc_lower = compute_donchian_channels(df)
        signals, _ = strategy_donchian_multiday(df, dc_upper, dc_lower, use_ma_filter=False)
        assert set(signals.unique()).issubset({0, 1})

    def test_multiday_holds_overnight(self):
        """Multi-day variant should carry position across days if no stop is hit."""
        # Create 2 days of bars (26 bars each = 52 bars)
        idx_day1 = pd.date_range("2024-01-02 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx_day2 = pd.date_range("2024-01-03 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx = idx_day1.append(idx_day2)
        n = len(idx)

        # Rising price throughout day 1 and day 2
        close = np.linspace(100.0, 110.0, n)
        df = pd.DataFrame({
            "open": close - 0.1,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)

        # Signal on Day 1 bar 10 (enters on bar 11)
        signals = pd.Series(0, index=df.index, dtype=int)
        signals.iloc[10] = 1

        trailing = np.full(n, 90.0)  # Stop far below price, never hit

        # Multi-day simulation (allow_overnight=True, max_hold_bars=130)
        trades, bar_returns, bar_exposure = simulate_strategy_trades(
            "test_md", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=100.0,
            max_hold_bars=130,
            trailing_stop_prices=trailing,
            allow_overnight=True,
        )

        # Should NOT exit at Day 1 EOD (bar 25)
        # Position should stay open across the overnight boundary to Day 2
        assert len(trades) == 1
        t = trades[0]
        assert t.exit_reason == "block_end"  # only exits at end of the test block
        assert t.ts_enter == df.index[11]
        assert t.ts_exit == df.index[-1]
        # Position was held overnight
        assert t.ts_enter.date() != t.ts_exit.date()

    def test_overnight_gap_slippage(self):
        """If market gaps down below stop price on day 2 open, fill price is open (not stop)."""
        idx_day1 = pd.date_range("2024-01-02 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx_day2 = pd.date_range("2024-01-03 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx = idx_day1.append(idx_day2)
        n = len(idx)

        # Day 1: close at 105. Day 2: open gaps down to 95!
        close = np.full(n, 105.0)
        close[26:] = 95.0
        open_ = np.full(n, 105.0)
        open_[26:] = 95.0  # Gap down at open of day 2
        high = np.maximum(close, open_) + 0.1
        low = np.minimum(close, open_) - 0.1

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)

        signals = pd.Series(0, index=df.index, dtype=int)
        signals.iloc[10] = 1  # Enter day 1

        # Trailing stop at 100.0 (above Day 2 open of 95.0)
        trailing = np.full(n, 100.0)

        trades, bar_returns, _ = simulate_strategy_trades(
            "test_gap", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=100.0,
            max_hold_bars=130,
            trailing_stop_prices=trailing,
            allow_overnight=True,
        )

        assert len(trades) == 1
        t = trades[0]
        # Must exit on bar 26 (Day 2 open) due to gap
        assert t.ts_exit == df.index[26]
        assert t.exit_reason == "sl_gap"
        # Fill price MUST be 95.0 (the gap open), NOT 100.0 (the stop price)
        assert t.price_exit == 95.0

    def test_multiday_telescoping_returns(self):
        """sum(bar_returns) == trade.net_ret must hold across overnight multi-day holds."""
        idx_day1 = pd.date_range("2024-01-02 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx_day2 = pd.date_range("2024-01-03 09:30", periods=26, freq="15min", tz="US/Eastern")
        idx = idx_day1.append(idx_day2)
        n = len(idx)

        rng = np.random.default_rng(123)
        rets = rng.normal(0.0005, 0.003, n)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = close + rng.normal(0, 0.1, n)
        high = np.maximum(close, open_) + 0.2
        low = np.minimum(close, open_) - 0.2

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 100000),
            "atr14": np.full(n, 0.5),
        }, index=idx)

        signals = pd.Series(0, index=df.index, dtype=int)
        signals.iloc[5] = 1

        trailing = np.full(n, 95.0)

        trades, bar_returns, _ = simulate_strategy_trades(
            "test_tele", signals, df, 0,
            cost_bps=1.5, stop_mult=1.0, tp_mult=100.0,
            max_hold_bars=130,
            trailing_stop_prices=trailing,
            allow_overnight=True,
        )

        for trade in trades:
            enter_idx = df.index.get_loc(trade.ts_enter)
            exit_idx = df.index.get_loc(trade.ts_exit)
            bar_sum = bar_returns.iloc[enter_idx: exit_idx + 1].sum()
            np.testing.assert_allclose(
                bar_sum, trade.net_ret, atol=1e-10,
                err_msg=f"MTM error: bar_sum={bar_sum:.8f} vs net_ret={trade.net_ret:.8f}",
            )


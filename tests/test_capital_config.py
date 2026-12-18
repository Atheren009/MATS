"""
tests/test_capital_config.py
============================
Unit test suite verifying MATS capital configuration and safety enforcement:
  - Starting equity: $5,000.00
  - Risk budget per trade: 1% ($50.00)
  - Maximum gross exposure: 100% ($5,000.00)
  - Cash reserve target: 10% ($500.00)
  - Mode: BACKTEST / PAPER TRADING ONLY
  - No live orders authorized (strict enforcement).
"""

from __future__ import annotations

import pytest

from ml_system.capital_config import (
    STARTING_EQUITY,
    RISK_BUDGET_PER_TRADE_PCT,
    RISK_BUDGET_DOLLARS,
    MAX_GROSS_EXPOSURE_PCT,
    MAX_GROSS_EXPOSURE_DOLLARS,
    CASH_RESERVE_TARGET_PCT,
    CASH_RESERVE_TARGET_DOLLARS,
    MAX_DEPLOYABLE_CAPITAL,
    EXECUTION_MODE,
    LIVE_ORDERS_AUTHORIZED,
    CapitalConfig,
    LiveOrdersNotAuthorizedError,
    calculate_position_size,
    enforce_no_live_orders,
)
from ml_system.execution.dynamic_risk import DynamicRiskManager
from ml_system.execution.alpaca_paper import AlpacaPaperTrader
from ml_system.signals.baseline_rules import Signal


class TestMATSCapitalConfigurationConstants:
    """Verifies all codified MATS capital configuration constants."""

    def test_starting_equity_is_5000(self):
        assert STARTING_EQUITY == 5_000.00

    def test_risk_budget_is_1_percent_50_dollars(self):
        assert RISK_BUDGET_PER_TRADE_PCT == 0.01
        assert RISK_BUDGET_DOLLARS == 50.00
        assert STARTING_EQUITY * RISK_BUDGET_PER_TRADE_PCT == 50.00

    def test_max_gross_exposure_is_100_percent_5000_dollars(self):
        assert MAX_GROSS_EXPOSURE_PCT == 1.00
        assert MAX_GROSS_EXPOSURE_DOLLARS == 5_000.00

    def test_cash_reserve_target_is_10_percent_500_dollars(self):
        assert CASH_RESERVE_TARGET_PCT == 0.10
        assert CASH_RESERVE_TARGET_DOLLARS == 500.00

    def test_deployable_capital_is_4500_dollars(self):
        assert MAX_DEPLOYABLE_CAPITAL == 4_500.00
        assert STARTING_EQUITY - CASH_RESERVE_TARGET_DOLLARS == 4_500.00

    def test_execution_mode_and_live_order_authorization(self):
        assert EXECUTION_MODE == "BACKTEST / PAPER TRADING ONLY"
        assert LIVE_ORDERS_AUTHORIZED is False


class TestCapitalConfigDataclass:
    """Tests behavior of the CapitalConfig dataclass."""

    def test_default_config_properties(self):
        cfg = CapitalConfig()
        assert cfg.starting_equity == 5_000.00
        assert cfg.risk_budget_dollars == 50.00
        assert cfg.max_gross_exposure_dollars == 5_000.00
        assert cfg.cash_reserve_dollars == 500.00
        assert cfg.max_deployable_capital == 4_500.00
        assert cfg.mode == "BACKTEST / PAPER TRADING ONLY"
        assert cfg.live_orders_authorized is False

    def test_cannot_authorize_live_orders_in_config(self):
        with pytest.raises(LiveOrdersNotAuthorizedError):
            CapitalConfig(live_orders_authorized=True)

    def test_invalid_parameters_raise(self):
        with pytest.raises(ValueError):
            CapitalConfig(starting_equity=-100.0)
        with pytest.raises(ValueError):
            CapitalConfig(risk_budget_pct=0.0)
        with pytest.raises(ValueError):
            CapitalConfig(max_gross_exposure_pct=1.5)  # cannot exceed 100%
        with pytest.raises(ValueError):
            CapitalConfig(cash_reserve_target_pct=1.0)


class TestSafetyEnforcement:
    """Tests strict prohibition of live orders."""

    def test_enforce_no_live_orders_passes_on_default(self):
        # Should execute silently without raising
        enforce_no_live_orders()

    def test_enforce_no_live_orders_raises_if_is_live_true(self):
        with pytest.raises(LiveOrdersNotAuthorizedError, match="CRITICAL SAFETY VIOLATION"):
            enforce_no_live_orders(is_live=True)

    def test_enforce_no_live_orders_raises_if_requested_mode_is_live(self):
        with pytest.raises(LiveOrdersNotAuthorizedError, match="CRITICAL SAFETY VIOLATION"):
            enforce_no_live_orders(requested_mode="LIVE")

    def test_enforce_no_live_orders_allows_paper_and_backtest(self):
        enforce_no_live_orders(requested_mode="BACKTEST")
        enforce_no_live_orders(requested_mode="PAPER")
        enforce_no_live_orders(requested_mode="BACKTEST / PAPER TRADING ONLY")

    def test_enforce_no_live_orders_rejects_live_alpaca_url(self):
        with pytest.raises(LiveOrdersNotAuthorizedError, match="live broker endpoint"):
            enforce_no_live_orders(broker_url="https://api.alpaca.markets")

    def test_enforce_no_live_orders_accepts_paper_alpaca_url(self):
        enforce_no_live_orders(broker_url="https://paper-api.alpaca.markets")


class TestPositionSizingCalculations:
    """Tests position sizing calculation compliance with MATS rules."""

    def test_normal_sizing_constrained_by_risk_budget(self):
        # QQQ at $500, stop at $490 (stop distance = $10.00)
        # Risk budget: $50.00
        # Shares by risk = 50 / 10 = 5 shares
        # Notional = 5 * 500 = $2,500 <= $4,500 deployable capital
        qty, diag = calculate_position_size(entry_price=500.0, stop_price=490.0)
        assert qty == 5
        assert diag["planned_notional"] == 2_500.00
        assert diag["planned_risk_dollars"] == 50.00
        assert diag["post_trade_cash_reserve"] == 2_500.00 >= 500.00

    def test_sizing_constrained_by_cash_reserve_and_deployable_capital(self):
        # QQQ at $500, tight stop at $498 (stop distance = $2.00)
        # Shares by risk = 50 / 2 = 25 shares ($12,500 notional - violates $5000 max exposure & $4500 cash)
        # Deployable capital = $4,500 (retaining $500 cash reserve)
        # Shares by deployable capital = 4500 / 500 = 9 shares
        qty, diag = calculate_position_size(entry_price=500.0, stop_price=498.0)
        assert qty == 9
        assert diag["planned_notional"] == 4_500.00 <= 4_500.00
        assert diag["planned_risk_dollars"] == 18.00 <= 50.00
        assert diag["post_trade_cash_reserve"] == 500.00  # exactly $500 cash reserve target preserved!

    def test_zero_shares_when_stop_distance_too_wide_for_single_share(self):
        # Stock at $500, stop at $440 (stop distance = $60.00)
        # A single share would risk $60.00 > $50.00 risk budget
        # System must NOT force 1 share!
        qty, diag = calculate_position_size(entry_price=500.0, stop_price=440.0)
        assert qty == 0
        assert diag["planned_notional"] == 0.0

    def test_zero_shares_when_price_exceeds_deployable_capital(self):
        # Expensive stock at $4,800 with stop at $4,790 (stop distance $10 -> 5 shares by risk)
        # Deployable capital is $4,500 (to retain $500 cash reserve)
        # 1 share costs $4,800 > $4,500 deployable capital
        qty, diag = calculate_position_size(entry_price=4_800.0, stop_price=4_790.0)
        assert qty == 0

    def test_respects_existing_open_gross_exposure(self):
        # Account already has $3,000 in open positions
        # Max gross exposure is $5,000 -> remaining exposure headroom is $2,000
        # Entry $200, stop $190 (stop dist $10 -> 5 shares by risk = $1,000 notional)
        qty, diag = calculate_position_size(
            entry_price=200.0,
            stop_price=190.0,
            current_equity=5_000.0,
            current_cash=2_000.0,
            current_gross_exposure=3_000.0,
        )
        # Cash = 2000 - 500 reserve = 1500 deployable
        # Remaining exposure = 5000 - 3000 = 2000
        # min(1500, 2000) = 1500 -> 1500 / 200 = 7 shares
        # Risk shares = 50 / 10 = 5 shares
        # min(5, 7) = 5 shares ($1000 notional)
        assert qty == 5
        assert diag["post_trade_gross_exposure"] == 4_000.00 <= 5_000.00
        assert diag["post_trade_cash_reserve"] == 1_000.00 >= 500.00


class TestDynamicRiskManagerIntegration:
    """Verifies DynamicRiskManager adheres to MATS capital constraints."""

    def test_dynamic_risk_manager_defaults(self):
        drm = DynamicRiskManager()
        assert drm.initial_capital == 5_000.00
        assert drm.equity == 5_000.00
        assert drm.base_risk_pct == 1.0  # 1%
        assert drm.max_gross_exposure_pct == 100.0  # 100%
        assert drm.cash_reserve_pct == 10.0  # 10%

    def test_dynamic_risk_manager_position_sizing(self):
        drm = DynamicRiskManager(initial_capital=5_000.0)
        # Trending regime: multiplier = 1.10 -> risk budget = 5000 * 0.01 * 1.10 = $55.00
        # QQQ entry $500, stop $490 (dist $10) -> floor(55 / 10) = 5 shares
        # Notional = 5 * 500 = $2,500 <= $4,500 (cash - 10% reserve)
        qty = drm.calculate_position_size(entry_price=500.0, stop_price=490.0, regime="trending", atr=3.0)
        assert qty == 5

    def test_dynamic_risk_manager_cash_reserve_limit(self):
        drm = DynamicRiskManager(initial_capital=5_000.0)
        # Very tight stop $1.0 on $500 stock -> 55 shares ($27,500 notional)
        # Deployable cash = 5000 - 500 = 4500 -> floor(4500 / 500) = 9 shares
        qty = drm.calculate_position_size(entry_price=500.0, stop_price=499.0, regime="trending", atr=0.5)
        assert qty == 9
        assert qty * 500.0 <= 4_500.00  # Cash reserve ($500) strictly preserved


class TestAlpacaPaperTraderIntegration:
    """Verifies AlpacaPaperTrader enforces paper mode and MATS sizing."""

    def test_alpaca_paper_trader_sizing(self):
        trader = AlpacaPaperTrader(equity_cap=5_000.0, risk_pct=1.0)
        assert trader.equity_cap == 5_000.0
        assert trader.risk_pct == 0.01  # 1%
        assert trader.cash_reserve_pct == 0.10  # 10%
        assert trader.max_exposure_pct == 1.00  # 100%

        sig = Signal(
            symbol="SPY",
            timestamp="2026-01-02 10:00:00",
            direction="long",
            strength=1.0,
            regime="trending",
            session="regular",
            entry_price=500.0,
            stop_price=490.0,
            tp_price=530.0,
            atr=3.0,
            rule="ema_cross_long",
        )
        qty = trader.calculate_qty(sig)
        assert qty == 5  # $50 risk / $10 stop = 5 shares ($2,500 notional <= $4,500 deployable)

    def test_alpaca_paper_trader_cash_reserve_bound(self):
        trader = AlpacaPaperTrader(equity_cap=5_000.0, risk_pct=1.0)
        sig = Signal(
            symbol="SPY",
            timestamp="2026-01-02 10:00:00",
            direction="long",
            strength=1.0,
            regime="trending",
            session="regular",
            entry_price=500.0,
            stop_price=498.0,  # $2 stop -> 25 shares ($12,500 notional)
            tp_price=506.0,
            atr=1.0,
            rule="ema_cross_long",
        )
        qty = trader.calculate_qty(sig)
        assert qty == 9  # Capped at floor(4500 / 500) = 9 shares

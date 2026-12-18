"""
ml_system/capital_config.py
===========================
MATS Capital Allocation and Risk Budgeting Specification.

Configuration parameters:
    - Starting Equity:             $5,000.00
    - Risk Budget per Trade:       1.0% ($50.00 at starting equity)
    - Maximum Gross Exposure:      100.0% ($5,000.00 at starting equity)
    - Cash Reserve Target:         10.0% ($500.00 at starting equity)
    - Available Deployable Capital: $4,500.00 ($5,000.00 - $500.00)
    - Execution Mode:              BACKTEST / PAPER TRADING ONLY
    - Live Orders:                 STRICTLY UNAUTHORIZED (raises on any live execution attempt)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

log = logging.getLogger("mats.capital")

# ---------------------------------------------------------------------------
# Global Capital & Safety Constants
# ---------------------------------------------------------------------------

STARTING_EQUITY: float = 5_000.00
RISK_BUDGET_PER_TRADE_PCT: float = 0.01          # 1.0%
RISK_BUDGET_DOLLARS: float = STARTING_EQUITY * RISK_BUDGET_PER_TRADE_PCT  # $50.00

MAX_GROSS_EXPOSURE_PCT: float = 1.00             # 100.0%
MAX_GROSS_EXPOSURE_DOLLARS: float = STARTING_EQUITY * MAX_GROSS_EXPOSURE_PCT  # $5,000.00

CASH_RESERVE_TARGET_PCT: float = 0.10            # 10.0%
CASH_RESERVE_TARGET_DOLLARS: float = STARTING_EQUITY * CASH_RESERVE_TARGET_PCT  # $500.00

MAX_DEPLOYABLE_CAPITAL: float = STARTING_EQUITY - CASH_RESERVE_TARGET_DOLLARS  # $4,500.00

EXECUTION_MODE: str = "BACKTEST / PAPER TRADING ONLY"
LIVE_ORDERS_AUTHORIZED: bool = False             # STRICTLY FORBIDDEN


# ---------------------------------------------------------------------------
# Safety Exceptions
# ---------------------------------------------------------------------------

class LiveOrdersNotAuthorizedError(RuntimeError):
    """Raised when any code attempts to submit, route, or authorize a live order."""
    pass


class CapitalConstraintViolationError(ValueError):
    """Raised when an allocation violates exposure, risk budget, or cash reserve limits."""
    pass


# ---------------------------------------------------------------------------
# Capital Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapitalConfig:
    """
    Immutable representation of MATS capital configuration.
    """
    starting_equity: float = STARTING_EQUITY
    risk_budget_pct: float = RISK_BUDGET_PER_TRADE_PCT
    max_gross_exposure_pct: float = MAX_GROSS_EXPOSURE_PCT
    cash_reserve_target_pct: float = CASH_RESERVE_TARGET_PCT
    mode: str = EXECUTION_MODE
    live_orders_authorized: bool = LIVE_ORDERS_AUTHORIZED

    def __post_init__(self) -> None:
        if self.live_orders_authorized:
            raise LiveOrdersNotAuthorizedError(
                "Live orders are strictly prohibited in MATS configuration. "
                "Mode must be BACKTEST / PAPER TRADING ONLY."
            )
        if self.starting_equity <= 0:
            raise ValueError(f"Starting equity must be positive, got {self.starting_equity}")
        if not (0.0 < self.risk_budget_pct <= 1.0):
            raise ValueError(f"Risk budget fraction must be in (0, 1], got {self.risk_budget_pct}")
        if not (0.0 < self.max_gross_exposure_pct <= 1.0):
            raise ValueError(f"Max gross exposure fraction must be in (0, 1], got {self.max_gross_exposure_pct}")
        if not (0.0 <= self.cash_reserve_target_pct < 1.0):
            raise ValueError(f"Cash reserve fraction must be in [0, 1), got {self.cash_reserve_target_pct}")

    @property
    def risk_budget_dollars(self) -> float:
        """Dollar risk budget at starting equity ($50.00)."""
        return self.starting_equity * self.risk_budget_pct

    @property
    def max_gross_exposure_dollars(self) -> float:
        """Max gross exposure at starting equity ($5,000.00)."""
        return self.starting_equity * self.max_gross_exposure_pct

    @property
    def cash_reserve_dollars(self) -> float:
        """Required cash reserve at starting equity ($500.00)."""
        return self.starting_equity * self.cash_reserve_target_pct

    @property
    def max_deployable_capital(self) -> float:
        """Deployable capital respecting the cash reserve ($4,500.00)."""
        return self.starting_equity - self.cash_reserve_dollars


# Default singleton instance
DEFAULT_CAPITAL_CONFIG = CapitalConfig()


# ---------------------------------------------------------------------------
# Safety Guards
# ---------------------------------------------------------------------------

def enforce_no_live_orders(
    requested_mode: Optional[str] = None,
    is_live: bool = False,
    broker_url: Optional[str] = None,
) -> None:
    """
    Enforces that the system is operating strictly in paper or backtest mode.
    Raises LiveOrdersNotAuthorizedError if any live order condition is detected.
    """
    if is_live or LIVE_ORDERS_AUTHORIZED:
        raise LiveOrdersNotAuthorizedError(
            "CRITICAL SAFETY VIOLATION: Live orders are NOT authorized. "
            "MATS execution is locked to BACKTEST / PAPER TRADING ONLY."
        )

    if requested_mode is not None:
        mode_upper = requested_mode.upper()
        if "LIVE" in mode_upper and "PAPER" not in mode_upper:
            raise LiveOrdersNotAuthorizedError(
                f"CRITICAL SAFETY VIOLATION: Mode '{requested_mode}' is not authorized. "
                "Only BACKTEST / PAPER TRADING ONLY is permitted."
            )

    if broker_url is not None:
        clean_url = broker_url.strip().lower()
        if "paper" not in clean_url and "alpaca.markets" in clean_url:
            raise LiveOrdersNotAuthorizedError(
                f"CRITICAL SAFETY VIOLATION: Broker URL '{broker_url}' appears to be a live broker endpoint. "
                "Only paper endpoints (e.g. https://paper-api.alpaca.markets) are allowed."
            )


# ---------------------------------------------------------------------------
# Sizing Calculator
# ---------------------------------------------------------------------------

def calculate_position_size(
    entry_price: float,
    stop_price: float,
    current_equity: float = STARTING_EQUITY,
    current_cash: float = STARTING_EQUITY,
    current_gross_exposure: float = 0.0,
    config: Optional[CapitalConfig] = None,
) -> Tuple[int, Dict[str, Any]]:
    """
    Calculate compliant position size (in shares) according to MATS capital rules.

    Constraints:
      1. Risk Budget: Dollar risk <= current_equity * risk_budget_pct (default $50.00).
      2. Max Gross Exposure: Total open notional + new notional <= current_equity * max_gross_exposure_pct ($5,000.00).
      3. Cash Reserve: Remaining cash after trade >= current_equity * cash_reserve_target_pct ($500.00).
      4. Single-trade notional cannot exceed deployable capital (min(investable_cash, remaining_exposure)).
      5. Minimum shares is 0 (does not force 1 share if 1 share violates the $50 risk budget or capital cap).

    Parameters
    ----------
    entry_price : float
        Planned execution entry price.
    stop_price : float
        Protective stop-loss price.
    current_equity : float
        Current marked-to-market account equity.
    current_cash : float
        Current available cash balance.
    current_gross_exposure : float
        Current total gross notional of existing open positions.
    config : CapitalConfig, optional
        Capital configuration to use (defaults to DEFAULT_CAPITAL_CONFIG).

    Returns
    -------
    Tuple[int, Dict[str, Any]]
        (allocated_shares, diagnostics_dict)
    """
    cfg = config or DEFAULT_CAPITAL_CONFIG
    enforce_no_live_orders()

    if entry_price <= 0 or stop_price <= 0:
        return 0, {"reason": "invalid_prices", "entry_price": entry_price, "stop_price": stop_price}

    stop_distance = abs(entry_price - stop_price)
    if stop_distance <= 0:
        return 0, {"reason": "zero_stop_distance", "entry_price": entry_price, "stop_price": stop_price}

    # 1. Dollar risk budget
    risk_budget_dollars = current_equity * cfg.risk_budget_pct
    max_shares_by_risk = int(math.floor(risk_budget_dollars / stop_distance))

    # 2. Cash reserve requirement
    cash_reserve_required = current_equity * cfg.cash_reserve_target_pct
    investable_cash = max(0.0, current_cash - cash_reserve_required)

    # 3. Maximum gross exposure limit
    max_exposure_allowed = current_equity * cfg.max_gross_exposure_pct
    remaining_exposure_headroom = max(0.0, max_exposure_allowed - current_gross_exposure)

    # 4. Investable capital headroom
    max_notional_for_trade = min(investable_cash, remaining_exposure_headroom)
    max_shares_by_exposure = int(math.floor(max_notional_for_trade / entry_price))

    # 5. Final constrained quantity
    allocated_qty = min(max_shares_by_risk, max_shares_by_exposure)
    allocated_qty = max(0, allocated_qty)

    notional = allocated_qty * entry_price
    actual_risk = allocated_qty * stop_distance

    diagnostics = {
        "current_equity": current_equity,
        "current_cash": current_cash,
        "risk_budget_dollars": risk_budget_dollars,
        "stop_distance": stop_distance,
        "max_shares_by_risk": max_shares_by_risk,
        "cash_reserve_required": cash_reserve_required,
        "investable_cash": investable_cash,
        "max_exposure_allowed": max_exposure_allowed,
        "remaining_exposure_headroom": remaining_exposure_headroom,
        "max_shares_by_exposure": max_shares_by_exposure,
        "allocated_qty": allocated_qty,
        "planned_notional": round(notional, 2),
        "planned_risk_dollars": round(actual_risk, 2),
        "post_trade_cash_reserve": round(current_cash - notional, 2),
        "post_trade_gross_exposure": round(current_gross_exposure + notional, 2),
    }

    return allocated_qty, diagnostics

"""
trade_qqq.py
============
Standalone QQQ (Nasdaq-100 ETF) trader using a QQQ-specific self-trained HMM.

Each ticker should use its own HMM trained on its own data.
Cross-market majority voting from AAPL/MSFT/SPY was causing regime mis-labelling
and degraded performance.  This script restores the original design.

Workflow:
    1. Load QQQ-specific HMM (trained via train_combined.py on QQQ's own bars).
    2. Load QQQ 1-min CSV and resample to 15-min.
    3. Classify regime using QQQ's own HMM — self-regime, no cross-market noise.
    4. Generate signals using the v2 baseline rules (3:1 R:R).
    5. Simulate each trade via the Smart Router (realistic fills + fees).
    6. Print full trade log and PnL summary.

Run:
    python trade_qqq.py

Optional flags:
    --start 2025-01-01     Only trade from this date onwards
    --end   2026-09-27     Only trade up to this date
    --qty   500            Position size in shares (default 500)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml_system.config import DEFAULT_TIMEFRAME, MODEL_DIR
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
    calculate_position_size,
    enforce_no_live_orders,
)
from ml_system.data.loader import DataLoader
from ml_system.models.hmm_regime import RegimeHMM
from ml_system.signals.baseline_rules import BaselineSignalGenerator, Signal

# Order Router for realistic execution costs
from order_router.exchange import Exchange, VENUE_CONFIGS
from order_router.models import Order, OrderSide, OrderType
from order_router.price_feed import Bar
from order_router.router import OrderRouter
from order_router.routing import SmartStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("trade_qqq")

QQQ_SYMBOL = "QQQ"


# ---------------------------------------------------------------------------
# Step 1 — Load QQQ's own self-trained HMM
# ---------------------------------------------------------------------------

def load_qqq_model() -> RegimeHMM:
    """
    Load QQQ's own HMM from saved_models/.
    Falls back to the anchor majority-vote if QQQ model is not found.
    Run train_combined.py to generate the QQQ-specific model.
    """
    # Primary: QQQ's own self-trained HMM
    qqq_path = MODEL_DIR / "hmm_QQQ_full.pkl"
    if qqq_path.exists():
        model = RegimeHMM.load(qqq_path)
        log.info("Loaded QQQ self-trained HMM (best regime accuracy)")
        return model

    # Fallback: train on SPY (closest correlated anchor) — never the 3-model vote
    spy_path = MODEL_DIR / "hmm_SPY_full.pkl"
    if spy_path.exists():
        log.warning(
            "QQQ self-model not found at %s. "
            "Falling back to SPY HMM (similar index-based price action). "
            "Run 'python train_combined.py' to generate the QQQ-specific model.",
            qqq_path,
        )
        return RegimeHMM.load(spy_path)

    raise FileNotFoundError(
        f"No HMM model found for QQQ.\n"
        f"Run  python train_combined.py  first to build the models."
    )


# ---------------------------------------------------------------------------
# Step 2 — Trade simulation (supports both 1-min and 15-min bar feeds)
# ---------------------------------------------------------------------------

def simulate_trade(
    signal: Signal,
    df_bars: pd.DataFrame,
    qty: Optional[int] = None,
    is_15min: bool = True,
    equity: float = STARTING_EQUITY,
    cash: float = STARTING_EQUITY,
) -> tuple[float, str, int]:
    """
    Simulate one round-trip through the Smart Router using MATS capital configuration.
    Returns (net_pnl, outcome_label, filled_qty).
    """
    enforce_no_live_orders()
    sig_time = pd.to_datetime(signal.timestamp, utc=True)
    future = df_bars[df_bars.index > sig_time] if is_15min else df_bars[df_bars.index >= (sig_time + pd.Timedelta(minutes=15))]
    if len(future) < 2:
        return 0.0, "insufficient_data", 0

    if qty is None:
        trade_qty, _ = calculate_position_size(
            entry_price=signal.entry_price,
            stop_price=signal.stop_price,
            current_equity=equity,
            current_cash=cash,
        )
    else:
        trade_qty = qty

    if trade_qty <= 0:
        return 0.0, "risk_budget_exceeded", 0

    # --- Entry ---
    entry_window = future.iloc[:1] if is_15min else future.iloc[:5]
    venues = {name: Exchange(name, cfg, symbol=signal.symbol) for name, cfg in VENUE_CONFIGS.items()}
    side = OrderSide.BUY if signal.direction == "long" else OrderSide.SELL
    order = Order(symbol=signal.symbol, side=side, order_type=OrderType.MARKET, quantity=trade_qty)
    bars_in = [
        Bar(signal.symbol, row.name, float(row.open), float(row.high), float(row.low), float(row.close),
            float(row.volume), float(row.get("trade_count", 0)), float(row.get("vwap", row.close)))
        for _, row in entry_window.iterrows()
    ]
    res_in = OrderRouter(venues=venues, strategy=SmartStrategy()).submit(order, bars_in)
    if res_in.total_filled == 0:
        actual_entry = float(entry_window.iloc[0]["open"])
        entry_cost = 0.0
        filled_qty = trade_qty
    else:
        actual_entry = res_in.avg_fill_price
        entry_cost   = res_in.total_fees
        filled_qty   = res_in.total_filled

    # --- Scan bars for SL / TP hit ---
    scan = future.iloc[1:] if is_15min else future.iloc[5:]
    if len(scan) == 0:
        scan = future.iloc[-1:]
    highs = scan["high"].values
    lows  = scan["low"].values
    exit_idx = len(scan) - 1
    raw_exit = float(scan["close"].iloc[-1])
    outcome  = "open"

    for k in range(len(scan)):
        if signal.direction == "long":
            if lows[k] <= signal.stop_price:
                raw_exit = signal.stop_price; outcome = "sl"; exit_idx = k; break
            elif highs[k] >= signal.tp_price:
                raw_exit = signal.tp_price;  outcome = "tp"; exit_idx = k; break
        else:
            if highs[k] >= signal.stop_price:
                raw_exit = signal.stop_price; outcome = "sl"; exit_idx = k; break
            elif lows[k] <= signal.tp_price:
                raw_exit = signal.tp_price;  outcome = "tp"; exit_idx = k; break

    # --- Exit via Smart Router ---
    exit_window = scan.iloc[exit_idx: exit_idx + 1] if is_15min else scan.iloc[exit_idx: exit_idx + 5]
    if len(exit_window) == 0:
        exit_window = scan.iloc[-1:]
    venues_out = {name: Exchange(name, cfg, symbol=signal.symbol) for name, cfg in VENUE_CONFIGS.items()}
    out_side   = OrderSide.SELL if signal.direction == "long" else OrderSide.BUY
    out_order  = Order(symbol=signal.symbol, side=out_side, order_type=OrderType.MARKET, quantity=filled_qty)
    bars_out = [
        Bar(signal.symbol, row.name, float(row.open), float(row.high), float(row.low), float(row.close),
            float(row.volume), float(row.get("trade_count", 0)), float(row.get("vwap", row.close)))
        for _, row in exit_window.iterrows()
    ]
    res_out    = OrderRouter(venues=venues_out, strategy=SmartStrategy()).submit(out_order, bars_out)
    actual_exit = res_out.avg_fill_price if res_out.total_filled > 0 else raw_exit
    exit_cost   = res_out.total_fees     if res_out.total_filled > 0 else 0.0

    gross = (actual_exit - actual_entry) * filled_qty if signal.direction == "long" \
            else (actual_entry - actual_exit) * filled_qty

    net = gross - entry_cost - exit_cost
    return round(net, 2), outcome, filled_qty


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    data_path: Optional[str] = None,
    start: Optional[str] = None,
    end:   Optional[str] = None,
    qty:   Optional[int] = None,
) -> None:

    enforce_no_live_orders()
    log.info("=" * 65)
    log.info("QQQ TRADER — MATS Capital Configuration & Safety Guard")
    log.info("  Starting Equity        : $%.2f", STARTING_EQUITY)
    log.info("  Risk Budget per Trade  : %.1f%% ($%.2f)", RISK_BUDGET_PER_TRADE_PCT * 100.0, RISK_BUDGET_DOLLARS)
    log.info("  Max Gross Exposure     : %.1f%% ($%.2f)", MAX_GROSS_EXPOSURE_PCT * 100.0, MAX_GROSS_EXPOSURE_DOLLARS)
    log.info("  Cash Reserve Target    : %.1f%% ($%.2f)", CASH_RESERVE_TARGET_PCT * 100.0, CASH_RESERVE_TARGET_DOLLARS)
    log.info("  Deployable Capital     : $%.2f", MAX_DEPLOYABLE_CAPITAL)
    log.info("  Execution Mode         : %s", EXECUTION_MODE)
    log.info("=" * 65)

    # --- Load QQQ's own HMM ---
    hmm = load_qqq_model()

    # --- Determine data source ---
    default_8yr = Path("Price Feed/QQQ_15min_2018-2026.csv")
    if data_path:
        csv_file = Path(data_path)
    elif default_8yr.exists():
        csv_file = default_8yr
    else:
        csv_file = Path("Price Feed/QQQ_1min_2024-2026.csv")

    log.info("Loading QQQ data from: %s", csv_file)
    loader = DataLoader(QQQ_SYMBOL, csv_path=csv_file)
    df_raw = loader.load()

    # Check if raw data is already 15-min
    is_15min = "15min" in csv_file.name or (len(df_raw) > 1 and (df_raw.index[1] - df_raw.index[0]) >= pd.Timedelta(minutes=14))
    if is_15min:
        df_resampled = df_raw
    else:
        df_resampled = loader.resample(DEFAULT_TIMEFRAME)

    df_features = loader.compute_features(df_resampled)
    df_bars_for_sim = df_raw

    # --- Optional date filter ---
    if start:
        ts = pd.to_datetime(start, utc=True)
        df_features = df_features[df_features.index >= ts]
        df_bars_for_sim = df_bars_for_sim[df_bars_for_sim.index >= ts]
    if end:
        te = pd.to_datetime(end, utc=True)
        df_features = df_features[df_features.index <= te]
        df_bars_for_sim = df_bars_for_sim[df_bars_for_sim.index <= te]

    log.info(
        "QQQ data: %d 15-min bars | %s → %s",
        len(df_features),
        df_features.index[0].date(),
        df_features.index[-1].date(),
    )

    # --- Self-regime classification ---
    log.info("Classifying QQQ regime with QQQ-specific HMM...")
    regimes = hmm.predict(df_features)
    dist = regimes.value_counts(normalize=True).round(3).to_dict()
    log.info("QQQ regime distribution: %s", dist)

    # --- Generate signals ---
    gen     = BaselineSignalGenerator(symbol=QQQ_SYMBOL)
    signals = gen.generate(df_features, regimes)

    if not signals:
        log.warning("No signals generated. Check date range or data coverage.")
        return

    log.info("Signals generated: %d", len(signals))

    # --- Simulate trades ---
    log.info("-" * 75)
    log.info("%-24s %-6s %-14s %-9s %-6s %-8s %-6s %-10s",
             "Timestamp", "Dir", "Rule", "Entry", "Qty", "ATR", "Exit", "Net PnL")
    log.info("-" * 75)

    results     = []
    total_pnl   = 0.0
    wins        = 0
    losses      = 0
    gross_gains = 0.0
    gross_losses = 0.0
    current_equity = STARTING_EQUITY
    current_cash   = STARTING_EQUITY

    for sig in signals:
        net, outcome, filled_qty = simulate_trade(
            sig, df_bars_for_sim, qty=qty, is_15min=is_15min,
            equity=current_equity, cash=current_cash,
        )

        if outcome in ("risk_budget_exceeded", "insufficient_data"):
            continue

        current_equity += net
        current_cash   += net
        total_pnl += net
        if net > 0:
            wins += 1
            gross_gains += net
        elif net < 0:
            losses += 1
            gross_losses += abs(net)

        trade_dt = pd.to_datetime(sig.timestamp, utc=True)
        results.append({
            "timestamp":   sig.timestamp,
            "year":        trade_dt.year,
            "direction":   sig.direction,
            "rule":        sig.rule,
            "regime":      sig.regime,
            "qty":         filled_qty,
            "entry":       sig.entry_price,
            "stop":        sig.stop_price,
            "tp":          sig.tp_price,
            "atr":         sig.atr,
            "outcome":     outcome,
            "net_pnl":     round(net, 2),
            "running_pnl": round(total_pnl, 2),
            "equity":      round(current_equity, 2),
        })

        pnl_str = f"+${net:,.2f}" if net >= 0 else f"-${abs(net):,.2f}"
        log.info(
            "%-24s %-6s %-14s $%-8.2f %-6d %-8.4f %-6s %s",
            sig.timestamp[:19],
            sig.direction.upper(),
            sig.rule[:14],
            sig.entry_price,
            filled_qty,
            sig.atr,
            outcome.upper(),
            pnl_str,
        )

    # --- Summary ---
    n  = len(results)
    win_rate      = wins / n * 100 if n else 0
    profit_factor = gross_gains / gross_losses if gross_losses > 0 else float("inf")

    log.info("=" * 65)
    log.info("SUMMARY — QQQ (Nasdaq-100 ETF)")
    log.info("  Symbol         : QQQ")
    log.info("  Regime model   : QQQ self-trained HMM")
    log.info("  Data source    : %s", csv_file)
    log.info("  Starting Equity: $%.2f", STARTING_EQUITY)
    log.info("  Final Equity   : $%.2f", current_equity)
    log.info("  Executed Trades: %d (of %d signals)", n, len(signals))
    log.info("  Wins           : %d", wins)
    log.info("  Losses         : %d", losses)
    log.info("  Win Rate       : %.1f%%", win_rate)
    log.info("  Gross Gains    : +$%.2f", gross_gains)
    log.info("  Gross Losses   : -$%.2f", gross_losses)
    log.info("  Profit Factor  : %.2f", profit_factor)
    log.info("  Net PnL        : $%.2f", total_pnl)
    log.info("  Sizing Model   : %s", f"Fixed {qty} shares" if qty else "Dynamic MATS (1% / $50 risk)")
    log.info("=" * 65)

    df_res = pd.DataFrame(results)
    if "year" in df_res.columns and df_res["year"].nunique() > 1:
        log.info("\nANNUAL PERFORMANCE BREAKDOWN:")
        log.info(f"{'Year':<6} {'Trades':<8} {'Wins':<6} {'Losses':<8} {'Win Rate':<10} {'Net PnL ($)':<14} {'Profit Factor':<12}")
        log.info("-" * 65)
        for year, group in df_res.groupby("year"):
            y_trades = len(group)
            y_wins = (group["net_pnl"] > 0).sum()
            y_losses = (group["net_pnl"] < 0).sum()
            y_wr = y_wins / y_trades * 100 if y_trades else 0.0
            y_pnl = group["net_pnl"].sum()
            y_gains = group[group["net_pnl"] > 0]["net_pnl"].sum()
            y_loss = group[group["net_pnl"] < 0]["net_pnl"].abs().sum()
            y_pf = y_gains / y_loss if y_loss > 0 else (float("inf") if y_gains > 0 else 0.0)
            log.info(f"{year:<6} {y_trades:<8} {y_wins:<6} {y_losses:<8} {y_wr:>6.1f}%    {y_pnl:>12,.2f}   {y_pf:>10.2f}")
        log.info("=" * 65)

    # --- Save trade log ---
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    df_res.to_csv(out_dir / "qqq_trades.csv", index=False)
    if is_15min and len(df_raw) > 20000:
        df_res.to_csv(out_dir / "qqq_8yr_trades.csv", index=False)
    log.info("Trade log saved → %s", out_dir / "qqq_trades.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trade QQQ using QQQ-specific self-trained HMM.")
    parser.add_argument("--data",  type=str, default=None, help="Path to CSV (default: 8-year 15min data if present)")
    parser.add_argument("--start", type=str, default=None, help="Start date e.g. 2025-01-01")
    parser.add_argument("--end",   type=str, default=None, help="End date   e.g. 2026-09-27")
    parser.add_argument("--qty",   type=int, default=None, help="Shares per trade (default: dynamic MATS sizing based on $50 risk)")
    args = parser.parse_args()

    run(data_path=args.data, start=args.start, end=args.end, qty=args.qty)

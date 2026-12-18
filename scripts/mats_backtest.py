"""
scripts/mats_backtest.py
========================
MATS Capital-Constrained Quantitative Backtest:
- Starting Equity:             $5,000.00
- Risk Budget per Trade:       1.0% ($50.00 base / dynamic with equity)
- Maximum Gross Exposure:      100.0% ($5,000.00 max notional)
- Cash Reserve Target:         10.0% ($500.00 reserved, max deployable $4,500.00)
- Mode:                        BACKTEST / PAPER TRADING ONLY
- Transaction Costs:           1.5 bps per side (3.0 bps round-trip)
- Datasets:
    1. Daily QQQ (2016-2026, ~10.8 years, 2,708 bars)
    2. 15-minute QQQ (2018-2026, ~8.0 years, 52,650 bars)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_system.capital_config import (
    STARTING_EQUITY,
    RISK_BUDGET_DOLLARS,
    RISK_BUDGET_PER_TRADE_PCT,
    MAX_GROSS_EXPOSURE_PCT,
    CASH_RESERVE_TARGET_PCT,
    calculate_position_size,
    DEFAULT_CAPITAL_CONFIG,
    enforce_no_live_orders,
)

COST_BPS_SIDE = 1.5
COST_FRAC_SIDE = COST_BPS_SIDE * 1e-4


# ---------------------------------------------------------------------------
# 1. Daily Trend Following Backtest Engine with Dollar Accounting
# ---------------------------------------------------------------------------

def run_daily_capital_backtest(
    df: pd.DataFrame,
    strategy_type: str = "donchian_15d",
    starting_equity: float = STARTING_EQUITY,
) -> Dict[str, Any]:
    """
    Simulates daily trend following with exact dollar portfolio accounting,
    cash reserve bounds, and 1% risk budgeting.
    """
    enforce_no_live_orders()

    if strategy_type == "donchian_15d":
        period_hi, period_lo, ma_p = 15, 15, 50
        name = "Donchian 15d Breakout"
    elif strategy_type == "turtle_20_10":
        period_hi, period_lo, ma_p = 20, 10, 200
        name = "Donchian 20/10 Turtle"
    elif strategy_type == "sma_200":
        period_hi, period_lo, ma_p = 1, 1, 200
        name = "SMA 200d Trend (Faber)"
    else:
        raise ValueError(f"Unknown strategy: {strategy_type}")

    n = len(df)
    dc_upper = df["high"].rolling(period_hi).max().shift(1)
    dc_lower = df["low"].rolling(period_lo).min().shift(1)
    ma = df["close"].rolling(ma_p).mean()

    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    dt_arr = df.index

    cash = starting_equity
    equity = starting_equity
    shares = 0
    entry_price = 0.0
    stop_price = 0.0
    entry_date = None
    trades: List[Dict[str, Any]] = []
    equity_curve: List[float] = []
    exposure_curve: List[float] = []

    warmup = max(period_hi, period_lo, ma_p) + 1

    for t in range(n):
        if t < warmup:
            equity_curve.append(starting_equity)
            exposure_curve.append(0.0)
            continue

        # Mark-to-market at start of day t
        open_p = open_arr[t]
        high_p = high_arr[t]
        low_p = low_arr[t]
        close_p = close_arr[t]
        dt = dt_arr[t]

        # 1. Manage open position
        if shares > 0:
            # Update trailing stop from previous close
            if strategy_type != "sma_200":
                new_stop = dc_lower.iloc[t]
                if not np.isnan(new_stop) and new_stop > stop_price:
                    stop_price = new_stop
            else:
                # For SMA 200, stop is the 200 SMA level
                stop_price = ma.iloc[t] if not np.isnan(ma.iloc[t]) else stop_price

            exit_hit = False
            exit_price = open_p
            exit_reason = ""

            # Check gap below stop at Open
            if open_p <= stop_price:
                exit_price = open_p
                exit_reason = "gap_stop"
                exit_hit = True
            elif low_p <= stop_price:
                exit_price = stop_price
                exit_reason = "stop_loss"
                exit_hit = True
            elif t == n - 1:
                exit_price = close_p
                exit_reason = "end_of_data"
                exit_hit = True

            if exit_hit:
                proceeds = shares * exit_price
                fee = proceeds * COST_FRAC_SIDE
                net_cash_received = proceeds - fee
                cash += net_cash_received

                gross_pnl = (exit_price - entry_price) * shares
                cost_total = (entry_price * shares * COST_FRAC_SIDE) + fee
                net_pnl = gross_pnl - cost_total
                ret_pct = net_pnl / (entry_price * shares)

                trades.append({
                    "strategy": name,
                    "entry_date": entry_date,
                    "exit_date": dt.date(),
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "shares": shares,
                    "notional": round(shares * entry_price, 2),
                    "gross_pnl": round(gross_pnl, 2),
                    "net_pnl": round(net_pnl, 2),
                    "cost": round(cost_total, 2),
                    "ret_pct": round(ret_pct * 100, 2),
                    "exit_reason": exit_reason,
                })

                shares = 0
                entry_price = 0.0
                stop_price = 0.0
                equity = cash
            else:
                # Position remains open; marked-to-market at close
                pos_mtm = shares * close_p
                equity = cash + pos_mtm

        else:
            equity = cash

        # 2. Check entry signal at day t Close -> execute at day t+1 Open
        if shares == 0 and t < n - 1:
            signal = False
            if strategy_type == "sma_200":
                if close_p > ma.iloc[t] and not np.isnan(ma.iloc[t]):
                    signal = True
                    calc_stop = ma.iloc[t]
            else:
                up_val = dc_upper.iloc[t]
                ma_val = ma.iloc[t]
                if not np.isnan(up_val) and not np.isnan(ma_val):
                    if close_p > up_val and close_p > ma_val:
                        signal = True
                        calc_stop = dc_lower.iloc[t] if not np.isnan(dc_lower.iloc[t]) else close_p * 0.95

            if signal:
                next_open = open_arr[t + 1]
                # Sizing via MATS capital config rules
                qty, diag = calculate_position_size(
                    entry_price=next_open,
                    stop_price=calc_stop,
                    current_equity=equity,
                    current_cash=cash,
                    current_gross_exposure=0.0,
                )

                if qty > 0:
                    trade_notional = qty * next_open
                    fee = trade_notional * COST_FRAC_SIDE
                    if cash >= (trade_notional + fee):
                        cash -= (trade_notional + fee)
                        shares = qty
                        entry_price = next_open
                        stop_price = calc_stop
                        entry_date = dt_arr[t + 1].date()

        gross_exp = (shares * close_p) / equity if (equity > 0 and shares > 0) else 0.0
        equity_curve.append(equity)
        exposure_curve.append(gross_exp)

    # Calculate performance metrics
    eq_series = pd.Series(equity_curve, index=df.index)
    returns = eq_series.pct_change().fillna(0.0)
    total_days = (df.index[-1] - df.index[0]).days
    years = total_days / 365.25

    final_equity = equity_curve[-1]
    net_profit = final_equity - starting_equity
    cagr = (final_equity / starting_equity) ** (1 / years) - 1.0 if final_equity > 0 else -1.0

    ann_vol = returns.std() * math.sqrt(252)
    sharpe = (returns.mean() * 252) / ann_vol if ann_vol > 0 else 0.0

    cummax = eq_series.cummax()
    drawdown = (eq_series - cummax) / cummax
    max_dd = drawdown.min()

    df_trades = pd.DataFrame(trades)
    n_trades = len(df_trades)
    wins = (df_trades["net_pnl"] > 0).sum() if n_trades > 0 else 0
    win_rate = (wins / n_trades) * 100 if n_trades > 0 else 0.0
    total_gain = df_trades.loc[df_trades["net_pnl"] > 0, "net_pnl"].sum() if n_trades > 0 else 0.0
    total_loss = abs(df_trades.loc[df_trades["net_pnl"] < 0, "net_pnl"].sum()) if n_trades > 0 else 0.0
    pf = total_gain / total_loss if total_loss > 0 else (float("inf") if total_gain > 0 else 0.0)
    avg_exp = np.mean(exposure_curve)

    return {
        "name": name,
        "starting_equity": starting_equity,
        "final_equity": final_equity,
        "net_profit": net_profit,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades": n_trades,
        "wins": wins,
        "win_rate": win_rate,
        "profit_factor": pf,
        "avg_exposure": avg_exp,
        "df_trades": df_trades,
        "eq_series": eq_series,
    }


# ---------------------------------------------------------------------------
# 2. Main Runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("   MATS QUANTITATIVE BACKTEST — CAPITAL CONSTRAINT AUDIT ($5,000)")
    print("   Risk Budget: 1% ($50) | Max Gross: 100% ($5,000) | Cash Reserve: 10% ($500)")
    print("   Mode: BACKTEST / PAPER TRADING ONLY")
    print("=" * 72)

    # 1. Run Daily Trend Following Strategies on QQQ (2016-2026)
    daily_csv = ROOT / "Price Feed" / "QQQ_daily_2016-2026.csv"
    if not daily_csv.exists():
        print(f"Error: {daily_csv} not found.")
        return

    df_daily = pd.read_csv(daily_csv, index_col=0, parse_dates=True).sort_index()
    print(f"\nLoaded QQQ Daily bars: {len(df_daily):,} bars ({df_daily.index[0].date()} to {df_daily.index[-1].date()})")

    results = []
    for strat in ["donchian_15d", "turtle_20_10", "sma_200"]:
        res = run_daily_capital_backtest(df_daily, strat)
        results.append(res)

    # Benchmark: Buy & Hold $5,000 QQQ
    bh_shares = int(math.floor(4500.0 / df_daily["open"].iloc[0])) # respects $500 reserve
    bh_cash = 5000.0 - (bh_shares * df_daily["open"].iloc[0])
    bh_final = bh_cash + (bh_shares * df_daily["close"].iloc[-1])
    bh_years = (df_daily.index[-1] - df_daily.index[0]).days / 365.25
    bh_cagr = (bh_final / 5000.0) ** (1 / bh_years) - 1.0

    bh_curve = bh_cash + (bh_shares * df_daily["close"])
    bh_ret = bh_curve.pct_change().fillna(0.0)
    bh_sharpe = (bh_ret.mean() * 252) / (bh_ret.std() * math.sqrt(252))
    bh_max_dd = ((bh_curve - bh_curve.cummax()) / bh_curve.cummax()).min()

    print("\n" + "-" * 72)
    print(f"{'Strategy / Asset':<26} | {'Final Eq':<10} | {'CAGR':<8} | {'Sharpe':<7} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}")
    print("-" * 72)

    for r in results:
        print(f"{r['name']:<26} | ${r['final_equity']:<9,.2f} | {r['cagr']*100:>6.2f}% | {r['sharpe']:>6.2f} | {r['max_dd']*100:>6.2f}% | {r['trades']:>6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f}")

    print(f"{'QQQ Buy & Hold ($5k init)':<26} | ${bh_final:<9,.2f} | {bh_cagr*100:>6.2f}% | {bh_sharpe:>6.2f} | {bh_max_dd*100:>6.2f}% | {'-':>6} | {'-':>6} | {'-':>5}")
    print("-" * 72)

    # Save summary & trade logs
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for r in results:
        if not r["df_trades"].empty:
            safe_name = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            r["df_trades"].to_csv(out_dir / f"trades_{safe_name}_5k.csv", index=False)

    print(f"\nAll trade logs saved to {out_dir}/")


if __name__ == "__main__":
    main()

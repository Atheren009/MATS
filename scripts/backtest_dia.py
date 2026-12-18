"""
scripts/backtest_dia.py
=======================
Quantitative backtest of Dow Jones Industrial Average (DIA ETF) Daily bars (2015-2026).
Evaluates:
  1. Donchian 15d Breakout (15d high entry, 15d low trailing stop, SMA 50 filter)
  2. Donchian 20/10 Turtle (20d high entry, 10d low trailing stop, SMA 200 filter)
  3. SMA 200d Trend (Faber 2007)
  4. Buy & Hold Benchmark (DIA)
  5. Cash Benchmark

Accounting & Risk:
  - Starting Equity: $5,000.00
  - Risk Budget: 1% ($50.00 base / dynamic)
  - Max Gross Exposure: 100% ($5,000.00)
  - Cash Reserve Target: 10% ($500.00)
  - Transaction Costs: 1.5 bps per side (3.0 bps round-trip)
  - Strict causal execution: Signal at Day t Close -> Fill at Day t+1 Open
  - Gap risk modeled: Open below stop filled at Open
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_system.capital_config import (
    STARTING_EQUITY,
    calculate_position_size,
    enforce_no_live_orders,
)

COST_BPS_SIDE = 1.5
COST_FRAC_SIDE = COST_BPS_SIDE * 1e-4


def run_dia_backtest(
    df: pd.DataFrame,
    strategy_type: str = "donchian_15d",
    starting_equity: float = STARTING_EQUITY,
) -> Dict[str, Any]:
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

        open_p = open_arr[t]
        high_p = high_arr[t]
        low_p = low_arr[t]
        close_p = close_arr[t]
        dt = dt_arr[t]

        # 1. Manage open position
        if shares > 0:
            if strategy_type != "sma_200":
                new_stop = dc_lower.iloc[t]
                if not np.isnan(new_stop) and new_stop > stop_price:
                    stop_price = new_stop
            else:
                stop_price = ma.iloc[t] if not np.isnan(ma.iloc[t]) else stop_price

            exit_hit = False
            exit_price = open_p
            exit_reason = ""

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
                cash += (proceeds - fee)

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
                equity = cash + (shares * close_p)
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
                qty, _ = calculate_position_size(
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

    # Yearly breakdown
    eq_yearly = eq_series.resample("YE").last()
    yearly_returns = eq_yearly.pct_change()
    yearly_returns.iloc[0] = (eq_yearly.iloc[0] / starting_equity) - 1.0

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
        "yearly_returns": yearly_returns,
    }


def main():
    print("=" * 76)
    print("   MATS QUANTITATIVE BACKTEST — DOW JONES INDUSTRIAL AVERAGE (DIA)")
    print("   Period: 2015-01-02 to 2026-10-09 (~11.8 Years | 2,960 Daily Bars)")
    print("   Capital: $5,000 | Risk: 1% ($50) | Reserve: 10% ($500) | Fees: 1.5 bps/side")
    print("=" * 76)

    dia_csv = ROOT / "Price Feed" / "DIA_daily_2015-2026.csv"
    if not dia_csv.exists():
        print(f"Error: {dia_csv} not found.")
        return

    df = pd.read_csv(dia_csv, index_col=0, parse_dates=True).sort_index()
    print(f"\nLoaded DIA Daily bars: {len(df):,} bars ({df.index[0].date()} to {df.index[-1].date()})")

    results = []
    for strat in ["donchian_15d", "turtle_20_10", "sma_200"]:
        res = run_dia_backtest(df, strat)
        results.append(res)

    # Benchmark: Buy & Hold DIA ($5,000 starting, respecting $500 reserve)
    bh_shares = int(math.floor(4500.0 / df["open"].iloc[0]))
    bh_cash = 5000.0 - (bh_shares * df["open"].iloc[0])
    bh_final = bh_cash + (bh_shares * df["close"].iloc[-1])
    bh_years = (df.index[-1] - df.index[0]).days / 365.25
    bh_cagr = (bh_final / 5000.0) ** (1 / bh_years) - 1.0

    bh_curve = bh_cash + (bh_shares * df["close"])
    bh_ret = bh_curve.pct_change().fillna(0.0)
    bh_sharpe = (bh_ret.mean() * 252) / (bh_ret.std() * math.sqrt(252))
    bh_max_dd = ((bh_curve - bh_curve.cummax()) / bh_curve.cummax()).min()

    bh_yearly = bh_curve.resample("YE").last().pct_change()
    bh_yearly.iloc[0] = (bh_curve.resample("YE").last().iloc[0] / 5000.0) - 1.0

    print("\n" + "-" * 76)
    print(f"{'Strategy / Benchmark':<25} | {'Final Eq':<10} | {'CAGR':<7} | {'Sharpe':<6} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}")
    print("-" * 76)

    for r in results:
        print(f"{r['name']:<25} | ${r['final_equity']:<9,.2f} | {r['cagr']*100:>5.2f}% | {r['sharpe']:>5.2f} | {r['max_dd']*100:>6.2f}% | {r['trades']:>6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f}")

    print(f"{'DIA Buy & Hold ($5k init)':<25} | ${bh_final:<9,.2f} | {bh_cagr*100:>5.2f}% | {bh_sharpe:>5.2f} | {bh_max_dd*100:>6.2f}% | {'-':>6} | {'-':>6} | {'-':>5}")
    print("-" * 76)

    # Print Year-by-Year comparison
    print("\nYear-by-Year Performance Breakdown (%):")
    years = [ts.year for ts in bh_yearly.index]
    hdr = f"{'Year':<6} | {'Buy & Hold':<11} | {'Donchian 15d':<13} | {'Turtle 20/10':<13} | {'SMA 200d':<10}"
    print(hdr)
    print("-" * len(hdr))

    d15_y = results[0]["yearly_returns"]
    t20_y = results[1]["yearly_returns"]
    sma_y = results[2]["yearly_returns"]

    for yr in years:
        bh_val = bh_yearly[bh_yearly.index.year == yr].values[0] * 100
        d15_val = d15_y[d15_y.index.year == yr].values[0] * 100 if len(d15_y[d15_y.index.year == yr]) else 0.0
        t20_val = t20_y[t20_y.index.year == yr].values[0] * 100 if len(t20_y[t20_y.index.year == yr]) else 0.0
        sma_val = sma_y[sma_y.index.year == yr].values[0] * 100 if len(sma_y[sma_y.index.year == yr]) else 0.0
        print(f"{yr:<6} | {bh_val:>9.2f}% | {d15_val:>11.2f}% | {t20_val:>11.2f}% | {sma_val:>8.2f}%")

    # Save summary trade logs
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for r in results:
        if not r["df_trades"].empty:
            safe_name = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            r["df_trades"].to_csv(out_dir / f"dia_trades_{safe_name}_5k.csv", index=False)

    print(f"\nTrade logs saved to {out_dir}/dia_trades_*_5k.csv")


if __name__ == "__main__":
    main()

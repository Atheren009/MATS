"""
scripts/trade_gold_5min.py
==========================
Quantitative backtest of Gold on 5-minute bars from 2023 to 2026 (146,128 bars).

Strategies:
  1. Donchian 20/10 Breakout (20-bar high entry, 10-bar low trailing stop)
  2. Donchian 40/20 Breakout (~3.3h / 1.6h channels)
  3. EMA 50/200 Trend Following (5-min golden cross)
  4. Benchmark: Buy & Hold Gold

Risk & Capital:
  - Starting Equity: $5,000.00
  - Risk Budget: 1.0% ($50.00 base / dynamic)
  - Leverage: 1:10 (10x purchasing power / margin bound)
  - Cash Reserve: 10% ($500.00)
  - Cost Model: 1.5 bps per side (3.0 bps round-trip)
  - Causal execution: Signal at bar t Close -> Fill at bar t+1 Open
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEED_PATH = ROOT / "Price Feed" / "GLD_5min_2023-2026.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COST_FRAC_SIDE = 1.5 * 1e-4


def run_5min_backtest(
    df: pd.DataFrame,
    strategy: str = "donchian_20_10",
    leverage: float = 10.0,
    starting_equity: float = 5000.0,
) -> Dict[str, Any]:
    if strategy == "donchian_20_10":
        p_hi, p_lo = 20, 10
        name = "Donchian 20/10 (5m)"
    elif strategy == "donchian_40_20":
        p_hi, p_lo = 40, 20
        name = "Donchian 40/20 (5m)"
    elif strategy == "ema_50_200":
        p_hi, p_lo = 50, 200
        name = "EMA 50/200 (5m)"
    else:
        raise ValueError(strategy)

    n = len(df)
    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    dt_arr = df.index

    if strategy.startswith("donchian"):
        ch_hi = df["high"].rolling(p_hi).max().shift(1).values
        ch_lo = df["low"].rolling(p_lo).min().shift(1).values
        ma = df["close"].rolling(50).mean().values
    else:
        ema_fast = df["close"].ewm(span=50, adjust=False).mean().values
        ema_slow = df["close"].ewm(span=200, adjust=False).mean().values

    cash = starting_equity
    equity = starting_equity
    hwm = starting_equity
    shares = 0
    entry_price = 0.0
    stop_price = 0.0
    entry_dt = None

    trades: List[Dict[str, Any]] = []
    eq_curve: List[float] = []
    warmup = max(p_hi, p_lo, 200) + 1

    for t in range(n):
        if t < warmup:
            eq_curve.append(starting_equity)
            continue

        o, h, l, c = open_arr[t], high_arr[t], low_arr[t], close_arr[t]
        dt = dt_arr[t]

        # 1. Manage open position
        if shares > 0:
            if strategy.startswith("donchian"):
                new_stop = ch_lo[t]
                if not np.isnan(new_stop) and new_stop > stop_price:
                    stop_price = new_stop
            else:
                stop_price = ema_slow[t]

            exit_hit = False
            exit_price = o
            exit_reason = ""

            if o <= stop_price:
                exit_price = o
                exit_reason = "gap_stop"
                exit_hit = True
            elif l <= stop_price:
                exit_price = stop_price
                exit_reason = "stop_loss"
                exit_hit = True
            elif strategy == "ema_50_200" and ema_fast[t] < ema_slow[t]:
                exit_price = o
                exit_reason = "cross_exit"
                exit_hit = True
            elif t == n - 1:
                exit_price = c
                exit_reason = "eod"
                exit_hit = True

            if exit_hit:
                gross_pnl = (exit_price - entry_price) * shares
                fee = (entry_price * shares + exit_price * shares) * COST_FRAC_SIDE
                net_pnl = gross_pnl - fee
                cash += net_pnl
                equity = cash

                trades.append({
                    "strategy": name,
                    "entry_dt": entry_dt,
                    "exit_dt": dt,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "shares": shares,
                    "net_pnl": round(net_pnl, 2),
                    "exit_reason": exit_reason,
                })
                shares = 0
                entry_price = 0.0
                stop_price = 0.0
            else:
                equity = cash + (c - entry_price) * shares
        else:
            equity = cash

        if equity > hwm:
            hwm = equity
        dd_pct = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0

        # Drawdown throttle
        if dd_pct < 3.0:
            dd_mult = 1.0
        elif dd_pct < 6.0:
            dd_mult = 0.75
        elif dd_pct < 8.0:
            dd_mult = 0.50
        elif dd_pct < 10.0:
            dd_mult = 0.25
        else:
            dd_mult = 0.0

        # 2. Entry signal at Close[t] -> Fill Open[t+1]
        if shares == 0 and t < n - 1 and dd_mult > 0:
            sig = False
            calc_stop = 0.0
            if strategy.startswith("donchian"):
                if c > ch_hi[t] and c > ma[t] and not np.isnan(ch_hi[t]):
                    sig = True
                    calc_stop = ch_lo[t] if not np.isnan(ch_lo[t]) else c * 0.99
            else:
                if ema_fast[t] > ema_slow[t] and ema_fast[t - 1] <= ema_slow[t - 1]:
                    sig = True
                    calc_stop = ema_slow[t]

            if sig:
                next_o = open_arr[t + 1]
                stop_dist = abs(next_o - calc_stop)
                if stop_dist > 0:
                    dollar_risk = equity * 0.01 * dd_mult
                    risk_shares = dollar_risk / stop_dist

                    # Purchasing power with leverage
                    reserve = equity * 0.10
                    avail_eq = max(0.0, equity - reserve)
                    max_notional = avail_eq * leverage
                    lev_shares = max_notional / next_o

                    alloc_shares = int(math.floor(min(risk_shares, lev_shares)))
                    if alloc_shares > 0:
                        margin_req = (alloc_shares * next_o) / leverage
                        if cash >= margin_req:
                            shares = alloc_shares
                            entry_price = next_o
                            stop_price = calc_stop
                            entry_dt = dt_arr[t + 1]

        eq_curve.append(equity)

    eq_series = pd.Series(eq_curve, index=df.index)
    ret = eq_series.pct_change().fillna(0.0)
    years = (df.index[-1] - df.index[0]).days / 365.25
    final_eq = eq_curve[-1]
    cagr = (final_eq / starting_equity) ** (1 / years) - 1.0 if final_eq > 0 else -1.0

    # 5-min bars: ~252 * 78 bars/year
    ppy = 252 * 78
    vol = ret.std() * math.sqrt(ppy)
    sharpe = (ret.mean() * ppy) / vol if vol > 0 else 0.0
    max_dd = ((eq_series - eq_series.cummax()) / eq_series.cummax()).min()

    df_t = pd.DataFrame(trades)
    n_t = len(df_t)
    wins = (df_t["net_pnl"] > 0).sum() if n_t > 0 else 0
    wr = (wins / n_t * 100) if n_t > 0 else 0.0
    gains = df_t.loc[df_t["net_pnl"] > 0, "net_pnl"].sum() if n_t > 0 else 0.0
    losses = abs(df_t.loc[df_t["net_pnl"] < 0, "net_pnl"].sum()) if n_t > 0 else 0.0
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)

    return {
        "name": name,
        "final_equity": final_eq,
        "net_pnl": final_eq - starting_equity,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades": n_t,
        "win_rate": wr,
        "profit_factor": pf,
        "df_trades": df_t,
    }


def main():
    print("Loading GLD 5-min dataset...")
    df = pd.read_csv(FEED_PATH, index_col=0, parse_dates=True).sort_index()
    print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")

    # Benchmark: Buy & Hold Gold
    bh_shares = int(4500.0 / df["open"].iloc[0])
    bh_cash = 5000.0 - (bh_shares * df["open"].iloc[0])
    bh_final = bh_cash + (bh_shares * df["close"].iloc[-1])
    bh_years = (df.index[-1] - df.index[0]).days / 365.25
    bh_cagr = (bh_final / 5000.0) ** (1 / bh_years) - 1.0

    bh_curve = bh_cash + (bh_shares * df["close"])
    bh_ret = bh_curve.pct_change().fillna(0.0)
    ppy = 252 * 78
    bh_sharpe = (bh_ret.mean() * ppy) / (bh_ret.std() * math.sqrt(ppy))
    bh_max_dd = ((bh_curve - bh_curve.cummax()) / bh_curve.cummax()).min()

    strats = ["donchian_20_10", "donchian_40_20", "ema_50_200"]
    results = [run_5min_backtest(df, s) for s in strats]

    print("\n" + "=" * 76)
    print("  GOLD 5-MIN BACKTEST (2023-2026) — 146,128 BARS (~3.8 YEARS)")
    print("  Capital: $5,000 | Dynamic Risk: 1% ($50) | 1:10 Leverage | Fees: 1.5 bps/side")
    print("=" * 76)

    hdr = f"{'Strategy':<25} | {'Final Eq':<10} | {'CAGR':<7} | {'Sharpe':<6} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}"
    print(hdr)
    print("-" * len(hdr))

    for r in results:
        print(f"{r['name']:<25} | ${r['final_equity']:<9,.2f} | {r['cagr']*100:>5.2f}% | {r['sharpe']:>5.2f} | {r['max_dd']*100:>6.2f}% | {r['trades']:>6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f}")

    print("-" * len(hdr))
    print(f"{'Gold Buy & Hold':<25} | ${bh_final:<9,.2f} | {bh_cagr*100:>5.2f}% | {bh_sharpe:>5.2f} | {bh_max_dd*100:>6.2f}% | {'-':>6} | {'-':>6} | {'-':>5}")

    for r in results:
        if not r["df_trades"].empty:
            safe = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            r["df_trades"].to_csv(RESULTS_DIR / f"gold_5m_trades_{safe}.csv", index=False)
    print(f"\nTrade logs saved to {RESULTS_DIR}/gold_5m_trades_*.csv")


if __name__ == "__main__":
    main()

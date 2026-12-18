"""
scripts/trade_gld_daily.py
==========================
Fetch Gold (GLD ETF) daily bars (2015-2026) and execute dynamic risk management
backtest with 1:10 leverage and lot sizing.

Features:
  - Starting Equity: $5,000.00
  - Dynamic Risk: 1.0% risk budget ($50 base), Drawdown throttle, ATR stop sizing
  - Leverage: 1:10 (Max gross exposure up to 10.0x / $50,000 notional, 10% margin)
  - Lot sizing: Minimum unit = 1 share lot
  - Cash reserve: 10% ($500 reserved margin cushion)
  - Transaction fee: 1.5 bps per side (3.0 bps round-trip)
  - Execution: Signal at Close[t] -> Fill at Open[t+1]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
PRICE_FEED = ROOT / "Price Feed" / "GLD_daily_2015-2026.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COST_FRAC_SIDE = 1.5 * 1e-4  # 1.5 bps


def fetch_gld_data() -> pd.DataFrame:
    if PRICE_FEED.exists():
        df = pd.read_csv(PRICE_FEED, index_col=0, parse_dates=True).sort_index()
        return df

    print("Fetching GLD daily bars (2015-2026)...")
    df = yf.download("GLD", start="2015-01-01", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.to_csv(PRICE_FEED)
    print(f"Saved {len(df)} bars to {PRICE_FEED}")
    return df


def backtest_gold(
    df: pd.DataFrame,
    strategy: str = "donchian_15d",
    leverage: float = 10.0,
    starting_equity: float = 5000.0,
    lot_size: int = 1,
) -> Dict[str, Any]:
    if strategy == "donchian_15d":
        p_hi, p_lo, ma_p = 15, 15, 50
        name = "Donchian 15d Breakout"
    elif strategy == "turtle_20_10":
        p_hi, p_lo, ma_p = 20, 10, 200
        name = "Donchian 20/10 Turtle"
    elif strategy == "sma_200":
        p_hi, p_lo, ma_p = 1, 1, 200
        name = "SMA 200d Trend (Faber)"
    else:
        raise ValueError(strategy)

    n = len(df)
    dc_hi = df["high"].rolling(p_hi).max().shift(1)
    dc_lo = df["low"].rolling(p_lo).min().shift(1)
    ma = df["close"].rolling(ma_p).mean()

    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    dt_arr = df.index

    cash = starting_equity
    equity = starting_equity
    hwm = starting_equity
    shares = 0
    entry_price = 0.0
    stop_price = 0.0
    entry_date = None

    trades: List[Dict[str, Any]] = []
    eq_curve: List[float] = []

    warmup = max(p_hi, p_lo, ma_p) + 1

    for t in range(n):
        if t < warmup:
            eq_curve.append(starting_equity)
            continue

        o, h, l, c = open_arr[t], high_arr[t], low_arr[t], close_arr[t]
        dt = dt_arr[t]

        # 1. Manage existing position
        if shares > 0:
            if strategy != "sma_200":
                new_stop = dc_lo.iloc[t]
                if not np.isnan(new_stop) and new_stop > stop_price:
                    stop_price = new_stop
            else:
                stop_price = ma.iloc[t] if not np.isnan(ma.iloc[t]) else stop_price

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
                    "entry_date": entry_date,
                    "exit_date": dt.date(),
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "shares": shares,
                    "notional": round(shares * entry_price, 2),
                    "net_pnl": round(net_pnl, 2),
                    "exit_reason": exit_reason,
                })
                shares = 0
                entry_price = 0.0
                stop_price = 0.0
            else:
                unrealized = (c - entry_price) * shares
                equity = cash + unrealized
        else:
            equity = cash

        if equity > hwm:
            hwm = equity
        dd_pct = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0

        # Drawdown de-risking multiplier
        if dd_pct < 3.0:
            dd_mult = 1.0
        elif dd_pct < 6.0:
            dd_mult = 0.75
        elif dd_pct < 8.0:
            dd_mult = 0.50
        elif dd_pct < 10.0:
            dd_mult = 0.25
        else:
            dd_mult = 0.0  # Kill switch

        # 2. Entry signal at Close[t] -> Fill Open[t+1]
        if shares == 0 and t < n - 1 and dd_mult > 0:
            sig = False
            if strategy == "sma_200":
                if c > ma.iloc[t] and not np.isnan(ma.iloc[t]):
                    sig = True
                    calc_stop = ma.iloc[t]
            else:
                if c > dc_hi.iloc[t] and c > ma.iloc[t] and not np.isnan(dc_hi.iloc[t]):
                    sig = True
                    calc_stop = dc_lo.iloc[t] if not np.isnan(dc_lo.iloc[t]) else c * 0.95

            if sig:
                next_o = open_arr[t + 1]
                stop_dist = abs(next_o - calc_stop)
                if stop_dist > 0:
                    # Dynamic risk: 1% equity * dd_mult
                    dollar_risk = equity * 0.01 * dd_mult
                    raw_shares_by_risk = dollar_risk / stop_dist

                    # Buying power with 1:10 leverage
                    reserve = equity * 0.10
                    avail_equity = max(0.0, equity - reserve)
                    max_notional = avail_equity * leverage
                    max_shares_by_lev = max_notional / next_o

                    target_shares = min(raw_shares_by_risk, max_shares_by_lev)
                    # Lot rounding
                    lots = int(math.floor(target_shares / lot_size))
                    alloc_shares = lots * lot_size

                    if alloc_shares > 0:
                        margin_required = (alloc_shares * next_o) / leverage
                        if cash >= margin_required:
                            shares = alloc_shares
                            entry_price = next_o
                            stop_price = calc_stop
                            entry_date = dt_arr[t + 1].date()

        eq_curve.append(equity)

    eq_series = pd.Series(eq_curve, index=df.index)
    ret = eq_series.pct_change().fillna(0.0)
    years = (df.index[-1] - df.index[0]).days / 365.25
    final_eq = eq_curve[-1]
    cagr = (final_eq / starting_equity) ** (1 / years) - 1.0 if final_eq > 0 else -1.0
    vol = ret.std() * math.sqrt(252)
    sharpe = (ret.mean() * 252) / vol if vol > 0 else 0.0
    max_dd = ((eq_series - eq_series.cummax()) / eq_series.cummax()).min()

    df_t = pd.DataFrame(trades)
    n_t = len(df_t)
    wins = (df_t["net_pnl"] > 0).sum() if n_t > 0 else 0
    wr = (wins / n_t * 100) if n_t > 0 else 0.0
    gains = df_t.loc[df_t["net_pnl"] > 0, "net_pnl"].sum() if n_t > 0 else 0.0
    losses = abs(df_t.loc[df_t["net_pnl"] < 0, "net_pnl"].sum()) if n_t > 0 else 0.0
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)

    # Yearly breakdown
    eq_yearly = eq_series.resample("YE").last()
    yr_ret = eq_yearly.pct_change()
    yr_ret.iloc[0] = (eq_yearly.iloc[0] / starting_equity) - 1.0

    return {
        "name": name,
        "leverage": leverage,
        "final_equity": final_eq,
        "net_pnl": final_eq - starting_equity,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades": n_t,
        "win_rate": wr,
        "profit_factor": pf,
        "df_trades": df_t,
        "yr_ret": yr_ret,
    }


def main():
    df = fetch_gld_data()
    print(f"Loaded Gold (GLD) Daily: {len(df):,} bars ({df.index[0].date()} to {df.index[-1].date()})")

    # Benchmarks: Buy & Hold GLD (1.0x cash)
    bh_shares = int(4500.0 / df["open"].iloc[0])
    bh_cash = 5000.0 - (bh_shares * df["open"].iloc[0])
    bh_final = bh_cash + (bh_shares * df["close"].iloc[-1])
    bh_years = (df.index[-1] - df.index[0]).days / 365.25
    bh_cagr = (bh_final / 5000.0) ** (1 / bh_years) - 1.0
    bh_curve = bh_cash + (bh_shares * df["close"])
    bh_ret = bh_curve.pct_change().fillna(0.0)
    bh_sharpe = (bh_ret.mean() * 252) / (bh_ret.std() * math.sqrt(252))
    bh_max_dd = ((bh_curve - bh_curve.cummax()) / bh_curve.cummax()).min()

    # Backtest with 1:10 Leverage
    strats = ["donchian_15d", "turtle_20_10", "sma_200"]
    res_10x = [backtest_gold(df, s, leverage=10.0) for s in strats]
    res_1x = [backtest_gold(df, s, leverage=1.0) for s in strats]

    print("\n" + "=" * 78)
    print("  GOLD (GLD) DYNAMIC RISK BACKTEST (2015-2026) — 1:10 LEVERAGE VS 1:1")
    print("  $5,000 Starting Equity | 1% Dynamic Risk | 10% Reserve | 1.5 bps fee")
    print("=" * 78)

    hdr = f"{'Strategy (Leverage)':<27} | {'Final Eq':<10} | {'CAGR':<7} | {'Sharpe':<6} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}"
    print(hdr)
    print("-" * len(hdr))

    for r in res_10x:
        lbl = f"{r['name']} (1:10)"
        print(f"{lbl:<27} | ${r['final_equity']:<9,.2f} | {r['cagr']*100:>5.2f}% | {r['sharpe']:>5.2f} | {r['max_dd']*100:>6.2f}% | {r['trades']:>6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f}")

    print("-" * len(hdr))
    for r in res_1x:
        lbl = f"{r['name']} (1:1)"
        print(f"{lbl:<27} | ${r['final_equity']:<9,.2f} | {r['cagr']*100:>5.2f}% | {r['sharpe']:>5.2f} | {r['max_dd']*100:>6.2f}% | {r['trades']:>6} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f}")

    print("-" * len(hdr))
    print(f"{'GLD Buy & Hold (1.0x)':<27} | ${bh_final:<9,.2f} | {bh_cagr*100:>5.2f}% | {bh_sharpe:>5.2f} | {bh_max_dd*100:>6.2f}% | {'-':>6} | {'-':>6} | {'-':>5}")

    # Save trades
    for r in res_10x:
        if not r["df_trades"].empty:
            safe = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            r["df_trades"].to_csv(RESULTS_DIR / f"gld_trades_{safe}_10x.csv", index=False)


if __name__ == "__main__":
    main()

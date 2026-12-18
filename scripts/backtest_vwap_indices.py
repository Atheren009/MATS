"""
scripts/backtest_vwap_indices.py
================================
Institutional VWAP & Volume Profile Strategy on Nasdaq (QQQ) & Dow Jones (DIA) 5-Minute Bars.

Key Strategy Components:
  1. Multi-Timeframe Macro Trend Alignment (Daily 50 SMA filter)
  2. Active US Equity Session Window (09:30 - 16:00 ET)
  3. Session-Anchored VWAP (±1.0 * σ bands)
  4. Session Volume Profile (POC, VAH, VAL at 70% Value Area)
  5. Asymmetric Target (2.5x ATR) & Dynamic Breakeven Stop (at +1.2x ATR)
  6. MATS Capital Rules: $5,000 Starting Equity | 1% Dynamic Risk | 1:10 Leverage | 1.5 bps fees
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

FEED_DIR = ROOT / "Price Feed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

from ml_system.signals.vwap_volume_profile import generate_vwap_vp_signals, VWAPVPSignal
from scripts.backtest_vwap_vp import backtest_vwap_vp

COST_FRAC_SIDE = 1.5 * 1e-4


def load_and_resample_5min(csv_path: Path, symbol: str) -> pd.DataFrame:
    print(f"Loading {symbol} 1-min data from {csv_path.name}...")
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    cols = [c for c in agg if c in df.columns]
    df_5m = df[cols].resample("5min", label="right", closed="right").agg({c: agg[c] for c in cols}).dropna(subset=["open"])

    # Filter to Regular Session 09:30 - 16:00 ET
    et = df_5m.index.tz_convert("US/Eastern")
    hm = et.hour * 100 + et.minute
    session_mask = (hm >= 930) & (hm <= 1600)
    df_5m = df_5m[session_mask].copy()

    print(f"  Resampled to {len(df_5m):,} regular-session 5-min bars ({df_5m.index[0].date()} to {df_5m.index[-1].date()})")
    return df_5m


def run_index_backtest(df_5m: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    print(f"\n--- Generating Enhanced VWAP & VP Signals for {symbol} ---")
    signals, ind_df = generate_vwap_vp_signals(
        df_5m,
        symbol=symbol,
        min_volume_mult=1.2,
        use_macro_filter=True,
        use_time_filter=True,
        selected_setups=("vwap_pullback", "vah_breakout", "val_rejection"),
    )
    print(f"  Total Signals: {len(signals):,}")
    s_types = pd.Series([s.setup for s in signals]).value_counts()
    for st, cnt in s_types.items():
        print(f"    - {st:<20}: {cnt:>5} signals")

    # Backtest with 1:10 Leverage
    res_10x = backtest_vwap_vp(df_5m, signals, leverage=10.0, starting_equity=5000.0)
    # Backtest unleveraged (1:1)
    res_1x = backtest_vwap_vp(df_5m, signals, leverage=1.0, starting_equity=5000.0)

    # Buy & Hold Benchmark
    bh_shares = int(4500.0 / df_5m["open"].iloc[0])
    bh_cash = 5000.0 - (bh_shares * df_5m["open"].iloc[0])
    bh_final = bh_cash + (bh_shares * df_5m["close"].iloc[-1])
    bh_years = (df_5m.index[-1] - df_5m.index[0]).days / 365.25
    bh_cagr = (bh_final / 5000.0) ** (1 / bh_years) - 1.0 if bh_years > 0 else 0.0

    bh_curve = bh_cash + (bh_shares * df_5m["close"])
    bh_ret = bh_curve.pct_change().fillna(0.0)
    ppy = 252 * 78
    bh_sharpe = (bh_ret.mean() * ppy) / (bh_ret.std() * math.sqrt(ppy)) if bh_ret.std() > 0 else 0.0
    bh_max_dd = ((bh_curve - bh_curve.cummax()) / bh_curve.cummax()).min()

    # Save trades
    if not res_10x["df_trades"].empty:
        out_csv = RESULTS_DIR / f"{symbol.lower()}_vwap_vp_trades_10x.csv"
        res_10x["df_trades"].to_csv(out_csv, index=False)
        print(f"  Trade log saved to {out_csv}")

    return {
        "symbol": symbol,
        "res_10x": res_10x,
        "res_1x": res_1x,
        "bh_final": bh_final,
        "bh_cagr": bh_cagr,
        "bh_sharpe": bh_sharpe,
        "bh_max_dd": bh_max_dd,
    }


def main():
    print("=" * 78)
    print("  INSTITUTIONAL VWAP & VOLUME PROFILE STRATEGY — NASDAQ (QQQ) & DOW (DIA)")
    print("  Timeframe: 5-Minute Regular Session Bars (2024-2026)")
    print("  $5,000 Equity | 1% Dynamic Risk | 1:10 Leverage | 1.5 bps fee")
    print("=" * 78)

    qqq_csv = FEED_DIR / "QQQ_1min_2024-2026.csv"
    dia_csv = FEED_DIR / "DIA_1min_2024-2026.csv"

    results = []
    if qqq_csv.exists():
        df_qqq = load_and_resample_5min(qqq_csv, "QQQ")
        r_qqq = run_index_backtest(df_qqq, "QQQ")
        results.append(r_qqq)

    if dia_csv.exists():
        df_dia = load_and_resample_5min(dia_csv, "DIA")
        r_dia = run_index_backtest(df_dia, "DIA")
        results.append(r_dia)

    print("\n" + "=" * 78)
    print("  QUANTITATIVE BACKTEST COMPARISON MATRIX (5-MIN VWAP + VOLUME PROFILE)")
    print("=" * 78)
    hdr = f"{'Asset / Config':<26} | {'Final Eq':<10} | {'CAGR':<7} | {'Sharpe':<6} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}"
    print(hdr)
    print("-" * len(hdr))

    for r in results:
        sym = r["symbol"]
        r10 = r["res_10x"]
        r1 = r["res_1x"]

        lbl_10 = f"{sym} VWAP+VP (1:10 Lev)"
        print(f"{lbl_10:<26} | ${r10['final_equity']:<9,.2f} | {r10['cagr']*100:>5.2f}% | {r10['sharpe']:>5.2f} | {r10['max_dd']*100:>6.2f}% | {r10['trades']:>6} | {r10['win_rate']:>5.1f}% | {r10['profit_factor']:>5.2f}")

        lbl_1 = f"{sym} VWAP+VP (1:1 Lev)"
        print(f"{lbl_1:<26} | ${r1['final_equity']:<9,.2f} | {r1['cagr']*100:>5.2f}% | {r1['sharpe']:>5.2f} | {r1['max_dd']*100:>6.2f}% | {r1['trades']:>6} | {r1['win_rate']:>5.1f}% | {r1['profit_factor']:>5.2f}")

        lbl_bh = f"{sym} Buy & Hold"
        print(f"{lbl_bh:<26} | ${r['bh_final']:<9,.2f} | {r['bh_cagr']*100:>5.2f}% | {r['bh_sharpe']:>5.2f} | {r['bh_max_dd']*100:>6.2f}% | {'-':>6} | {'-':>6} | {'-':>5}")
        print("-" * len(hdr))

    # Print Setup Breakdown for each asset
    for r in results:
        sym = r["symbol"]
        df_t = r["res_10x"]["df_trades"]
        if not df_t.empty:
            print(f"\n{sym} Performance by Setup Type (1:10 Leverage):")
            s_hdr = f"{'Setup Type':<20} | {'Trades':<6} | {'Win%':<6} | {'Net PnL':<10} | {'Profit Factor':<5}"
            print(s_hdr)
            print("-" * len(s_hdr))
            for st in df_t["setup"].unique():
                sub = df_t[df_t["setup"] == st]
                st_n = len(sub)
                st_wins = (sub["net_pnl"] > 0).sum()
                st_wr = (st_wins / st_n * 100) if st_n > 0 else 0.0
                st_pnl = sub["net_pnl"].sum()
                st_gains = sub.loc[sub["net_pnl"] > 0, "net_pnl"].sum()
                st_losses = abs(sub.loc[sub["net_pnl"] < 0, "net_pnl"].sum())
                st_pf = st_gains / st_losses if st_losses > 0 else float("inf")
                print(f"{st:<20} | {st_n:>6} | {st_wr:>5.1f}% | ${st_pnl:>9,.2f} | {st_pf:>5.2f}")


if __name__ == "__main__":
    main()

"""
scripts/backtest_vwap_vp.py
===========================
Enhanced Quantitative backtest of VWAP & Volume Profile strategy on Gold (2023-2026).

Incorporates:
  1. Multi-Timeframe Macro Trend Alignment (Daily 50 SMA filter)
  2. Active Institutional Liquidity Window (08:30 - 14:30 ET)
  3. Four Strategy Setups (Upper Band Momentum, VAH Breakout, VWAP Pullback, VAL Rejection)
  4. Positive Skew Profit Targets (2.5x ATR) + Dynamic Breakeven Stop
  5. 1:10 Leverage & 1% Dynamic Risk Sizing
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

FEED_PATH = ROOT / "Price Feed" / "GLD_5min_2023-2026.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

from ml_system.signals.vwap_volume_profile import generate_vwap_vp_signals, VWAPVPSignal

COST_FRAC_SIDE = 1.5 * 1e-4  # 1.5 bps per side


def backtest_vwap_vp(
    df: pd.DataFrame,
    signals: List[VWAPVPSignal],
    leverage: float = 10.0,
    starting_equity: float = 5000.0,
    trail_with_vwap: bool = True,
) -> Dict[str, Any]:
    cash = starting_equity
    equity = starting_equity
    hwm = starting_equity

    sig_dict: Dict[pd.Timestamp, VWAPVPSignal] = {s.timestamp: s for s in signals}

    trades: List[Dict[str, Any]] = []
    eq_curve: List[float] = []

    open_arr = df["open"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    dt_arr = df.index
    n = len(df)

    shares = 0
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    entry_dt = None
    cur_setup = ""
    cur_atr = 0.0
    is_breakeven = False

    for t in range(n):
        o, h, l, c = open_arr[t], high_arr[t], low_arr[t], close_arr[t]
        dt = dt_arr[t]

        # 1. Check open position
        if shares > 0:
            # Dynamic Breakeven update
            if not is_breakeven and h >= entry_price + 1.2 * cur_atr:
                stop_price = max(stop_price, entry_price + 0.05)
                is_breakeven = True

            exit_hit = False
            exit_price = o
            exit_reason = ""

            # Stop loss check
            if o <= stop_price:
                exit_price = o
                exit_reason = "gap_stop"
                exit_hit = True
            elif l <= stop_price:
                exit_price = stop_price
                exit_reason = "stop_loss"
                exit_hit = True
            # Take profit check
            elif h >= target_price:
                exit_price = target_price
                exit_reason = "take_profit"
                exit_hit = True
            elif t == n - 1:
                exit_price = c
                exit_reason = "eod"
                exit_hit = True

            if exit_hit:
                gross = (exit_price - entry_price) * shares
                fee = (entry_price * shares + exit_price * shares) * COST_FRAC_SIDE
                net = gross - fee
                cash += net
                equity = cash

                trades.append({
                    "setup": cur_setup,
                    "entry_dt": entry_dt,
                    "exit_dt": dt,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "shares": shares,
                    "notional": round(shares * entry_price, 2),
                    "net_pnl": round(net, 2),
                    "exit_reason": exit_reason,
                })
                shares = 0
                entry_price = 0.0
                stop_price = 0.0
                target_price = 0.0
                is_breakeven = False
            else:
                equity = cash + (c - entry_price) * shares
        else:
            equity = cash

        if equity > hwm:
            hwm = equity
        dd_pct = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0

        # Drawdown de-risking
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

        # 2. Check entry signal at bar t Close -> Fill at bar t+1 Open
        if shares == 0 and dt in sig_dict and t < n - 1 and dd_mult > 0:
            sig = sig_dict[dt]
            next_o = open_arr[t + 1]
            stop_dist = abs(next_o - sig.stop_price)

            if stop_dist > 0.05:
                dollar_risk = equity * 0.01 * dd_mult * sig.confidence
                risk_shares = dollar_risk / stop_dist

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
                        stop_price = sig.stop_price
                        target_price = sig.target_price
                        entry_dt = dt_arr[t + 1]
                        cur_setup = sig.setup
                        cur_atr = sig.atr
                        is_breakeven = False

        eq_curve.append(equity)

    eq_s = pd.Series(eq_curve, index=df.index)
    ret = eq_s.pct_change().fillna(0.0)
    years = (df.index[-1] - df.index[0]).days / 365.25
    final_eq = eq_curve[-1]
    cagr = (final_eq / starting_equity) ** (1 / years) - 1.0 if final_eq > 0 else -1.0
    ppy = 252 * 78
    vol = ret.std() * math.sqrt(ppy)
    sharpe = (ret.mean() * ppy) / vol if vol > 0 else 0.0
    max_dd = ((eq_s - eq_s.cummax()) / eq_s.cummax()).min()

    df_t = pd.DataFrame(trades)
    n_t = len(df_t)
    wins = (df_t["net_pnl"] > 0).sum() if n_t > 0 else 0
    wr = (wins / n_t * 100) if n_t > 0 else 0.0
    gains = df_t.loc[df_t["net_pnl"] > 0, "net_pnl"].sum() if n_t > 0 else 0.0
    losses = abs(df_t.loc[df_t["net_pnl"] < 0, "net_pnl"].sum()) if n_t > 0 else 0.0
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)

    return {
        "final_equity": final_eq,
        "net_pnl": final_eq - starting_equity,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades": n_t,
        "win_rate": wr,
        "profit_factor": pf,
        "df_trades": df_t,
        "eq_series": eq_s,
    }


def main():
    print("Loading 5-minute Gold dataset...")
    df = pd.read_csv(FEED_PATH, index_col=0, parse_dates=True).sort_index()
    print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")

    print("\nComputing Enhanced Macro-Filtered VWAP & Volume Profile Signals...")
    signals, ind_df = generate_vwap_vp_signals(
        df, symbol="GLD", use_macro_filter=True, use_time_filter=True
    )
    print(f"Total High-Conviction Signals Generated: {len(signals):,}")

    s_types = pd.Series([s.setup for s in signals]).value_counts()
    for st, cnt in s_types.items():
        print(f"  - {st:<24}: {cnt:>5} signals")

    # Run backtest with 1:10 Leverage
    print("\nRunning Capital-Constrained Backtest (1:10 Leverage)...")
    res_10x = backtest_vwap_vp(df, signals, leverage=10.0)

    # Run backtest with 1:1 Leverage
    print("Running Unleveraged Backtest (1:1 Leverage)...")
    res_1x = backtest_vwap_vp(df, signals, leverage=1.0)

    print("\n" + "=" * 78)
    print("   ENHANCED GOLD VWAP & VOLUME PROFILE BACKTEST RESULTS (2023-2026)")
    print("   Macro 50 SMA Filter + US Session Window + Breakeven Trailing Stop")
    print("   Starting Equity: $5,000 | Dynamic Risk: 1% ($50) | Fees: 1.5 bps/side")
    print("=" * 78)

    print(f"{'Configuration':<28} | {'Final Eq':<10} | {'CAGR':<7} | {'Sharpe':<6} | {'Max DD':<8} | {'Trades':<6} | {'Win%':<6} | {'PF':<5}")
    print("-" * 78)
    print(f"{'Enhanced VWAP+VP (1:10 Lev)':<28} | ${res_10x['final_equity']:<9,.2f} | {res_10x['cagr']*100:>5.2f}% | {res_10x['sharpe']:>5.2f} | {res_10x['max_dd']*100:>6.2f}% | {res_10x['trades']:>6} | {res_10x['win_rate']:>5.1f}% | {res_10x['profit_factor']:>5.2f}")
    print(f"{'Enhanced VWAP+VP (1:1 Lev)':<28} | ${res_1x['final_equity']:<9,.2f} | {res_1x['cagr']*100:>5.2f}% | {res_1x['sharpe']:>5.2f} | {res_1x['max_dd']*100:>6.2f}% | {res_1x['trades']:>6} | {res_1x['win_rate']:>5.1f}% | {res_1x['profit_factor']:>5.2f}")
    print("-" * 78)

    # Setup Breakdown
    df_t = res_10x["df_trades"]
    if not df_t.empty:
        print("\nPerformance by Setup Type (1:10 Leverage):")
        hdr = f"{'Setup Type':<24} | {'Trades':<6} | {'Win%':<6} | {'Net PnL':<10} | {'Profit Factor':<5}"
        print(hdr)
        print("-" * len(hdr))
        for st in df_t["setup"].unique():
            sub = df_t[df_t["setup"] == st]
            st_n = len(sub)
            st_wins = (sub["net_pnl"] > 0).sum()
            st_wr = (st_wins / st_n * 100) if st_n > 0 else 0.0
            st_pnl = sub["net_pnl"].sum()
            st_gains = sub.loc[sub["net_pnl"] > 0, "net_pnl"].sum()
            st_losses = abs(sub.loc[sub["net_pnl"] < 0, "net_pnl"].sum())
            st_pf = st_gains / st_losses if st_losses > 0 else float("inf")
            print(f"{st:<24} | {st_n:>6} | {st_wr:>5.1f}% | ${st_pnl:>9,.2f} | {st_pf:>5.2f}")

        log_file = RESULTS_DIR / "vwap_vp_enhanced_trades.csv"
        df_t.to_csv(log_file, index=False)
        print(f"\nTrade log saved to {log_file}")


if __name__ == "__main__":
    main()

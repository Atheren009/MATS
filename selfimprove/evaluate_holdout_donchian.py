"""
selfimprove/evaluate_holdout_donchian.py
========================================
Single, strictly audited holdout evaluation of Donchian Breakout and Donchian Multiday
on QQQ 15-minute bars (May 1, 2026 - October 9, 2026).

CRITICAL GUARDS:
1. One-time execution: refuses to re-run if output already exists.
2. Completely frozen strategy logic, zero retuning.
3. Strict out-of-sample accounting: fill at t+1 open, 1.5 bps/side cost.
4. Benchmark comparison against Cash, Buy & Hold, and Exposure-Matched QQQ (0.243x).
5. OLS factor decomposition: Beta, Jensen's Alpha, t-stat, Information Ratio.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from selfimprove.config import (
    COST_BPS_PER_SIDE,
    PERIODS_PER_YEAR,
    GLOBAL_SEED,
)
from selfimprove.data import BarLoader
from selfimprove.split import compute_split
from selfimprove.features import compute_base_features
from selfimprove.donchian_breakout import (
    compute_donchian_channels,
    strategy_donchian_breakout,
    strategy_donchian_multiday,
    DC_PERIOD_HIGH,
    DC_PERIOD_LOW,
)
from selfimprove.walkforward_strategies import (
    simulate_strategy_trades,
    simulate_buy_and_hold,
    simulate_cash,
    simulate_exposure_matched_qqq,
    compute_statistics,
    TradeRecord,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("holdout_eval")

def evaluate_holdout(symbol: str = "QQQ"):
    out_dir = ROOT / "results"
    out_file = out_dir / "holdout_evaluation_results.csv"

    if out_file.exists():
        log.warning("Holdout results already exist at %s -- REFUSING TO RE-RUN.", out_file)
        df_existing = pd.read_csv(out_file)
        print(df_existing.to_string(index=False))
        return

    log.info("Starting SINGLE frozen holdout evaluation for %s...", symbol)
    loader = BarLoader(symbol)
    df_all = loader.load_all_unsafe()
    split = compute_split({symbol: df_all.index})

    cutoff = split.holdout_cutoff
    log.info("Holdout Cutoff: %s (Duration: %s to %s)", cutoff.date(), cutoff.date(), df_all.index[-1].date())

    # Load dev (for warm-up) and holdout bars
    df_dev = loader.load_dev(cutoff)
    df_holdout = loader.load_holdout(cutoff, allow_holdout=True, caller="donchian_final_eval")

    # Combine 100 dev bars before cutoff for channel & SMA warm-up so holdout starts causal without NaNs
    warmup_bars = 100
    df_warmup = df_dev.iloc[-warmup_bars:]
    df_eval = pd.concat([df_warmup, df_holdout])
    df_eval = df_eval[~df_eval.index.duplicated(keep="first")].sort_index()

    # Compute features and channels across warmup + holdout
    feat_eval = compute_base_features(df_eval)
    dc_upper, dc_lower = compute_donchian_channels(feat_eval, DC_PERIOD_HIGH, DC_PERIOD_LOW)

    # Slice strictly to holdout bars
    holdout_idx = df_holdout.index
    test_df = feat_eval.loc[holdout_idx]
    dc_upper_ho = dc_upper.loc[holdout_idx]
    dc_lower_ho = dc_lower.loc[holdout_idx]

    log.info("Holdout regular session bars to evaluate: %d", len(test_df))

    # Generate signals
    s_don, don_trailing = strategy_donchian_breakout(test_df, dc_upper_ho, dc_lower_ho)
    s_don_md, don_trailing_md = strategy_donchian_multiday(test_df, dc_upper_ho, dc_lower_ho)

    # Simulate strategies on holdout
    # 1. Donchian Intraday
    tr_don, r_don, exp_don = simulate_strategy_trades(
        "Donchian_Breakout", s_don, test_df, block_idx=999,
        cost_bps=1.5, stop_mult=1.0, tp_mult=3.0, max_hold_bars=26,
        trailing_stop_prices=don_trailing, allow_overnight=False,
    )

    # 2. Donchian Multiday
    tr_don_md, r_don_md, exp_don_md = simulate_strategy_trades(
        "Donchian_Multiday", s_don_md, test_df, block_idx=999,
        cost_bps=1.5, stop_mult=1.0, tp_mult=3.0, max_hold_bars=130,
        trailing_stop_prices=don_trailing_md, allow_overnight=True,
    )

    # 3. Cash
    r_cash, exp_cash = simulate_cash(test_df)

    # 4. Buy & Hold (1.0x QQQ)
    r_bnh, exp_bnh = simulate_buy_and_hold(test_df)

    # 5. Exposure-Matched QQQ (0.243x static beta)
    r_mat, exp_mat = simulate_exposure_matched_qqq(test_df, target_exposure=0.243)

    results_dict = {
        "Donchian_Breakout": (tr_don, r_don, exp_don),
        "Donchian_Multiday": (tr_don_md, r_don_md, exp_don_md),
        "Cash": ([], r_cash, exp_cash),
        "Buy_And_Hold": ([], r_bnh, exp_bnh),
        "Exposure_Matched_QQQ": ([], r_mat, exp_mat),
    }

    # Compute full statistics
    table_rows = []
    r_qqq = r_bnh.values

    for name, (trades, r_s, exp_s) in results_dict.items():
        m = compute_statistics(name, trades, r_s, exp_s, n_benchmark_trials=5)

        # Regression alpha/beta vs QQQ
        valid = np.isfinite(r_s.values) & np.isfinite(r_qqq)
        y = r_s.values[valid]
        x = r_qqq[valid]
        if len(y) > 10 and np.std(x) > 0 and np.std(y) > 0:
            reg = stats.linregress(x, y)
            beta = round(float(reg.slope), 3)
            alpha_ann = round(float(reg.intercept * PERIODS_PER_YEAR * 100.0), 2)
            alpha_t = round(float(reg.intercept / reg.intercept_stderr), 2) if reg.intercept_stderr > 0 else 0.0
            alpha_p = round(float(2 * (1 - stats.norm.cdf(abs(alpha_t)))), 4)
        else:
            beta, alpha_ann, alpha_t, alpha_p = 0.0, 0.0, 0.0, 1.0

        ci_str = f"[{m.sharpe_ci_lo:.2f}, {m.sharpe_ci_hi:.2f}]"
        table_rows.append({
            "Strategy":           name,
            "Trades":             m.total_trades,
            "Win Rate":           f"{m.win_rate:.1f}%",
            "Profit Factor":      f"{m.profit_factor:.2f}",
            "Expectancy (bps)":   f"{m.net_expectancy_bps:+.1f}",
            "CAGR (%)":           f"{m.cagr:+.2f}%",
            "Sharpe (Ann)":       f"{m.sharpe:.2f}",
            "Sharpe 95% CI":      ci_str,
            "Sortino":            f"{m.sortino:.2f}",
            "Max DD (%)":         f"{m.max_drawdown_pct:.2f}%",
            "Avg Exposure":       f"{m.avg_gross_exposure:.3f}x",
            "Costs (bps)":        f"{m.total_cost_bps:.1f}",
            "Beta":               beta,
            "Alpha (%/yr)":       f"{alpha_ann:+.2f}%",
            "Alpha t-stat":       f"{alpha_t:+.2f}",
            "Alpha p-val":        f"{alpha_p:.4f}",
            "DSR":                f"{m.deflated_sharpe:.3f}",
            "Status":             m.status,
        })

    df_out = pd.DataFrame(table_rows)

    # Save to disk
    df_out.to_csv(out_file, index=False)
    log.info("Saved holdout results to %s", out_file)

    # Save holdout trade logs
    if tr_don:
        pd.DataFrame([vars(t) for t in tr_don]).to_csv(out_dir / "holdout_trades_donchian_breakout.csv", index=False)
    if tr_don_md:
        pd.DataFrame([vars(t) for t in tr_don_md]).to_csv(out_dir / "holdout_trades_donchian_multiday.csv", index=False)

    print("\n" + "=" * 130)
    print("  MATS QQQ 15-MIN RESEARCH HARNESS — FROZEN HOLDOUT OOS EVALUATION (SINGLE RUN)")
    print("=" * 130)
    print(df_out.to_string(index=False))
    print("=" * 130)

if __name__ == "__main__":
    evaluate_holdout()

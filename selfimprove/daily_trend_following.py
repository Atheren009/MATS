"""
selfimprove/daily_trend_following.py
====================================
Rigorous daily trend following evaluation on QQQ daily bars (2016-2026).

Implements:
1. Donchian_15d_Breakout: 15-day upper breakout, 15-day lower channel trailing stop, SMA(50) filter.
2. Donchian_20_10_Turtle: 20-day upper breakout, 10-day lower channel trailing stop, SMA(200) filter.
3. SMA_200d_Trend: Classic Faber (2007) tactical asset allocation rule (Long when Close > 200 SMA, flat otherwise).
4. Dual_SMA_50_200: Golden Cross / Death Cross trend following.

Enforces:
- Causal execution: Signal at Day t Close -> Fill at Day t+1 Open.
- Realistic gap execution: Stop orders filled at Open if market gaps below stop.
- Transaction costs: 1.5 bps per side (3.0 bps round-trip).
- Max gross exposure capped at 1.0x.
- Fair benchmarks: Cash, Buy & Hold QQQ (1.0x), and Exposure-Matched QQQ.
- Factor regression: Beta, annualized Jensen's Alpha, t-stat, Information Ratio.
- Yearly breakdown (2016-2026).
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("daily_trend")

PERIODS_PER_YEAR_DAILY = 252
COST_BPS_ROUND_TRIP = 3.0  # 1.5 bps per side


@dataclass
class DailyTradeRecord:
    strategy:    str
    dt_enter:    pd.Timestamp
    dt_exit:     pd.Timestamp
    days_held:   int
    price_enter: float
    price_exit:  float
    exit_reason: str
    gross_ret:   float
    net_ret:     float


@dataclass
class DailyMetrics:
    name:              str
    total_trades:      int
    wins:              int
    losses:            int
    win_rate:          float
    profit_factor:     float
    net_expectancy_bps:float
    cagr:              float
    sharpe:            float
    sharpe_ci_lo:      float
    sharpe_ci_hi:      float
    sortino:           float
    max_drawdown_pct:  float
    avg_gross_exposure:float
    total_cost_bps:    float
    beta:              float
    alpha_ann_pct:     float
    alpha_tstat:       float
    alpha_pval:        float
    r2:                float
    info_ratio:        float


def load_qqq_daily(csv_path: Optional[Path] = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = ROOT / "Price Feed" / "QQQ_daily_2016-2026.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run fetch_qqq_daily.py first.")
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df = df.sort_index()
    return df


def simulate_daily_channel_strategy(
    df_daily: pd.DataFrame,
    strategy_name: str,
    period_high: int = 15,
    period_low: int = 15,
    ma_filter_period: int = 50,
    cost_bps: float = 1.5,
) -> tuple[list[DailyTradeRecord], pd.Series, pd.Series]:
    """
    Causal daily Donchian breakout trend-following simulation:
    - Upper channel: highest high of last period_high days, shifted by 1.
    - Lower channel: lowest low of last period_low days, shifted by 1.
    - Entry: Close[t] > Upper[t] and Close[t] > MA[t] -> Fill at Open[t+1].
    - Exit: Trailing stop at Lower channel. If Open[t+1] <= stop -> fill at Open (gap).
    """
    n = len(df_daily)
    cost_frac = cost_bps * 1e-4

    dc_upper = df_daily["high"].rolling(period_high).max().shift(1)
    dc_lower = df_daily["low"].rolling(period_low).min().shift(1)
    ma = df_daily["close"].rolling(ma_filter_period).mean()

    open_arr = df_daily["open"].values
    high_arr = df_daily["high"].values
    low_arr  = df_daily["low"].values
    close_arr = df_daily["close"].values
    dt_arr = df_daily.index

    upper_arr = dc_upper.values
    lower_arr = dc_lower.values
    ma_arr = ma.values

    trades: list[DailyTradeRecord] = []
    bar_returns = pd.Series(0.0, index=df_daily.index)
    bar_exposure = pd.Series(0.0, index=df_daily.index)

    in_pos = False
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_dt_enter = None
    stop_price = 0.0

    # Minimum warmup required
    warmup = max(period_high, period_low, ma_filter_period) + 1

    for t in range(warmup, n):
        # 1. Position evaluation & exit check
        if in_pos:
            bar_exposure.iloc[t] = 1.0
            days_held = t - pos_entry_idx
            
            # Update trailing stop from lower channel
            if not np.isnan(lower_arr[t]):
                stop_price = lower_arr[t]

            exit_hit = False
            exit_price = open_arr[t]
            exit_reason = ""

            # Check gap down at Open
            if open_arr[t] <= stop_price:
                exit_price = open_arr[t]
                exit_reason = "sl_gap"
                exit_hit = True
            elif low_arr[t] <= stop_price:
                exit_price = stop_price
                exit_reason = "sl"
                exit_hit = True
            elif t == n - 1:
                # End of dataset
                exit_price = close_arr[t]
                exit_reason = "eod_sample"
                exit_hit = True

            if exit_hit:
                gross_ret = np.log(exit_price / pos_entry_price)
                net_ret = gross_ret - 2 * cost_frac

                prev_ref = pos_entry_price if days_held == 0 else close_arr[t - 1]
                last_bar_gross = np.log(exit_price / prev_ref)
                bar_returns.iloc[t] = last_bar_gross - 2 * cost_frac

                trades.append(DailyTradeRecord(
                    strategy    = strategy_name,
                    dt_enter    = pos_dt_enter,
                    dt_exit     = dt_arr[t],
                    days_held   = days_held,
                    price_enter = round(pos_entry_price, 2),
                    price_exit  = round(exit_price, 2),
                    exit_reason = exit_reason,
                    gross_ret   = gross_ret,
                    net_ret     = net_ret,
                ))
                in_pos = False
            else:
                prev_price = open_arr[t] if days_held == 0 else close_arr[t - 1]
                bar_returns.iloc[t] = np.log(close_arr[t] / prev_price)

        # 2. Entry signal evaluation at Day t Close -> Fill at Day t+1 Open
        if not in_pos and t < n - 1:
            if not np.isnan(upper_arr[t]) and not np.isnan(ma_arr[t]):
                # Entry breakout condition
                if close_arr[t] > upper_arr[t] and close_arr[t] > ma_arr[t]:
                    in_pos = True
                    pos_entry_price = open_arr[t + 1]
                    pos_entry_idx = t + 1
                    pos_dt_enter = dt_arr[t + 1]
                    stop_price = lower_arr[t + 1] if not np.isnan(lower_arr[t + 1]) else pos_entry_price * 0.95

    return trades, bar_returns, bar_exposure


def simulate_daily_moving_average_strategy(
    df_daily: pd.DataFrame,
    strategy_name: str,
    fast_period: int = 50,
    slow_period: int = 200,
    cost_bps: float = 1.5,
) -> tuple[list[DailyTradeRecord], pd.Series, pd.Series]:
    """
    Moving average trend following (e.g. Close > 200 SMA or 50 > 200 SMA).
    Signal at Day t Close -> Fill at Day t+1 Open.
    """
    n = len(df_daily)
    cost_frac = cost_bps * 1e-4

    if fast_period == 0:
        # Single MA rule: Close > slow_period SMA
        ma_slow = df_daily["close"].rolling(slow_period).mean()
        is_bull = (df_daily["close"] > ma_slow).shift(0)  # evaluated at Close[t]
    else:
        # Dual MA rule: fast_period SMA > slow_period SMA
        ma_fast = df_daily["close"].rolling(fast_period).mean()
        ma_slow = df_daily["close"].rolling(slow_period).mean()
        is_bull = (ma_fast > ma_slow).shift(0)

    open_arr = df_daily["open"].values
    close_arr = df_daily["close"].values
    dt_arr = df_daily.index
    bull_arr = is_bull.values

    trades: list[DailyTradeRecord] = []
    bar_returns = pd.Series(0.0, index=df_daily.index)
    bar_exposure = pd.Series(0.0, index=df_daily.index)

    in_pos = False
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_dt_enter = None

    warmup = slow_period + 1

    for t in range(warmup, n):
        # 1. If in position, check if exit signaled at yesterday's close
        if in_pos:
            bar_exposure.iloc[t] = 1.0
            days_held = t - pos_entry_idx

            # Exit if yesterday's close crossed below MA
            exit_hit = (not bull_arr[t - 1]) or (t == n - 1)
            exit_reason = "ma_cross" if (not bull_arr[t - 1]) else "eod_sample"

            if exit_hit:
                exit_price = open_arr[t] if t < n - 1 else close_arr[t]
                gross_ret = np.log(exit_price / pos_entry_price)
                net_ret = gross_ret - 2 * cost_frac

                prev_ref = pos_entry_price if days_held == 0 else close_arr[t - 1]
                last_bar_gross = np.log(exit_price / prev_ref)
                bar_returns.iloc[t] = last_bar_gross - 2 * cost_frac

                trades.append(DailyTradeRecord(
                    strategy    = strategy_name,
                    dt_enter    = pos_dt_enter,
                    dt_exit     = dt_arr[t],
                    days_held   = days_held,
                    price_enter = round(pos_entry_price, 2),
                    price_exit  = round(exit_price, 2),
                    exit_reason = exit_reason,
                    gross_ret   = gross_ret,
                    net_ret     = net_ret,
                ))
                in_pos = False
            else:
                prev_price = open_arr[t] if days_held == 0 else close_arr[t - 1]
                bar_returns.iloc[t] = np.log(close_arr[t] / prev_price)

        # 2. Check for entry at Day t Close -> enter Day t+1 Open
        if not in_pos and t < n - 1:
            if bull_arr[t]:
                in_pos = True
                pos_entry_price = open_arr[t + 1]
                pos_entry_idx = t + 1
                pos_dt_enter = dt_arr[t + 1]

    return trades, bar_returns, bar_exposure


def compute_daily_statistics(
    name: str,
    trades: list[DailyTradeRecord],
    bar_returns: pd.Series,
    bar_exposure: pd.Series,
    r_qqq: pd.Series,
    ppy: int = PERIODS_PER_YEAR_DAILY,
) -> DailyMetrics:
    valid = np.isfinite(bar_returns.values) & np.isfinite(r_qqq.values)
    r = bar_returns.values[valid]
    x_mkt = r_qqq.values[valid]
    n_bars = len(r)

    n_trades = len(trades)
    if n_trades > 0:
        net_rets = np.array([t.net_ret for t in trades])
        wins = int(np.sum(net_rets > 0))
        losses = int(np.sum(net_rets < 0))
        win_rate = (wins / n_trades) * 100.0

        gains = net_rets[net_rets > 0].sum()
        loss_abs = np.abs(net_rets[net_rets < 0]).sum()
        profit_factor = float(gains / loss_abs) if loss_abs > 0 else (float("inf") if gains > 0 else 0.0)
        net_expectancy_bps = float(np.mean(net_rets) * 10000.0)
    else:
        wins, losses = 0, 0
        win_rate, profit_factor, net_expectancy_bps = 0.0, 0.0, 0.0

    if n_bars < 2 or r.std() == 0:
        return DailyMetrics(
            name=name, total_trades=n_trades, wins=wins, losses=losses,
            win_rate=win_rate, profit_factor=profit_factor,
            net_expectancy_bps=net_expectancy_bps, cagr=0.0, sharpe=0.0,
            sharpe_ci_lo=0.0, sharpe_ci_hi=0.0, sortino=0.0, max_drawdown_pct=0.0,
            avg_gross_exposure=float(bar_exposure.mean()), total_cost_bps=0.0,
            beta=0.0, alpha_ann_pct=0.0, alpha_tstat=0.0, alpha_pval=1.0, r2=0.0, info_ratio=0.0
        )

    # Annualized Sharpe & Sortino
    sr = float(r.mean() / r.std() * np.sqrt(ppy))
    neg_r = r[r < 0]
    downside_std = float(np.sqrt(np.mean(neg_r ** 2))) if len(neg_r) > 0 else 1e-6
    sortino = float(r.mean() / downside_std * np.sqrt(ppy)) if downside_std > 0 else 0.0

    # CAGR & Max Drawdown
    years = max(n_bars / ppy, 0.1)
    cum_ret = np.cumsum(r)
    eq_curve = np.exp(cum_ret)
    cagr = float((eq_curve[-1] ** (1.0 / years)) - 1.0) * 100.0

    peak = np.maximum.accumulate(eq_curve)
    drawdowns = (peak - eq_curve) / peak
    max_dd = float(np.max(drawdowns)) * 100.0

    avg_exposure = float(bar_exposure.mean())
    total_cost_bps = float(n_trades * COST_BPS_ROUND_TRIP)

    # Stationary block bootstrap CI on Sharpe (block_size = 10 days = 2 weeks)
    block_size = 10
    n_boot = 1000
    rng = np.random.default_rng(42)
    boot_sharpes = np.empty(n_boot)
    n_blocks = int(np.ceil(n_bars / block_size))

    for b in range(n_boot):
        starts = rng.integers(0, max(n_bars - block_size, 1), size=n_blocks)
        sample = np.concatenate([r[s: s + block_size] for s in starts])[:n_bars]
        s_std = sample.std()
        boot_sharpes[b] = (sample.mean() / s_std * np.sqrt(ppy)) if s_std > 0 else 0.0

    ci_lo = float(np.percentile(boot_sharpes, 2.5))
    ci_hi = float(np.percentile(boot_sharpes, 97.5))

    # Factor regression vs QQQ
    if np.std(x_mkt) > 0 and np.std(r) > 0:
        res = stats.linregress(x_mkt, r)
        beta = float(res.slope)
        alpha_ann_pct = float(res.intercept * ppy * 100.0)
        alpha_tstat = float(res.intercept / res.intercept_stderr) if res.intercept_stderr > 0 else 0.0
        alpha_pval = float(2 * (1 - norm.cdf(abs(alpha_tstat))))
        r2 = float(res.rvalue ** 2)

        residuals = r - (res.intercept + res.slope * x_mkt)
        te = float(np.std(residuals) * np.sqrt(ppy))
        info_ratio = float((res.intercept * ppy) / te) if te > 0 else 0.0
    else:
        beta, alpha_ann_pct, alpha_tstat, alpha_pval, r2, info_ratio = 0.0, 0.0, 0.0, 1.0, 0.0, 0.0

    return DailyMetrics(
        name               = name,
        total_trades       = n_trades,
        wins               = wins,
        losses             = losses,
        win_rate           = round(win_rate, 1),
        profit_factor      = round(profit_factor, 2),
        net_expectancy_bps = round(net_expectancy_bps, 1),
        cagr               = round(cagr, 2),
        sharpe             = round(sr, 2),
        sharpe_ci_lo       = round(ci_lo, 2),
        sharpe_ci_hi       = round(ci_hi, 2),
        sortino            = round(sortino, 2),
        max_drawdown_pct   = round(max_dd, 2),
        avg_gross_exposure = round(avg_exposure, 3),
        total_cost_bps     = round(total_cost_bps, 1),
        beta               = round(beta, 3),
        alpha_ann_pct      = round(alpha_ann_pct, 2),
        alpha_tstat        = round(alpha_tstat, 2),
        alpha_pval         = round(alpha_pval, 4),
        r2                 = round(r2, 3),
        info_ratio         = round(info_ratio, 2),
    )


def run_daily_trend_following_evaluation():
    df_daily = load_qqq_daily()
    log.info("Loaded QQQ daily data: %d bars from %s to %s",
             len(df_daily), df_daily.index[0].date(), df_daily.index[-1].date())

    # Benchmark: QQQ Buy & Hold daily log return
    r_qqq = np.log(df_daily["close"] / df_daily["close"].shift(1)).fillna(0.0)
    exp_qqq = pd.Series(1.0, index=df_daily.index)

    # 1. Evaluate candidate daily trend following strategies
    strategies: dict[str, tuple[list[DailyTradeRecord], pd.Series, pd.Series]] = {}

    # Strategy 1: Donchian 15d Breakout (Source)
    log.info("Simulating Donchian 15d Breakout...")
    tr_dc15, r_dc15, exp_dc15 = simulate_daily_channel_strategy(
        df_daily, "Donchian_15d_Breakout", period_high=15, period_low=15, ma_filter_period=50
    )
    strategies["Donchian_15d_Breakout"] = (tr_dc15, r_dc15, exp_dc15)

    # Strategy 2: Donchian 20-10 Turtle Trend Following
    log.info("Simulating Donchian 20/10 Turtle...")
    tr_t20, r_t20, exp_t20 = simulate_daily_channel_strategy(
        df_daily, "Donchian_20_10_Turtle", period_high=20, period_low=10, ma_filter_period=200
    )
    strategies["Donchian_20_10_Turtle"] = (tr_t20, r_t20, exp_t20)

    # Strategy 3: SMA 200d Trend (Faber 2007)
    log.info("Simulating SMA 200d Trend...")
    tr_sma200, r_sma200, exp_sma200 = simulate_daily_moving_average_strategy(
        df_daily, "SMA_200d_Trend", fast_period=0, slow_period=200
    )
    strategies["SMA_200d_Trend"] = (tr_sma200, r_sma200, exp_sma200)

    # Strategy 4: Golden Cross Dual SMA 50/200
    log.info("Simulating Dual SMA 50/200 Golden Cross...")
    tr_dual, r_dual, exp_dual = simulate_daily_moving_average_strategy(
        df_daily, "Dual_SMA_50_200", fast_period=50, slow_period=200
    )
    strategies["Dual_SMA_50_200"] = (tr_dual, r_dual, exp_dual)

    # Benchmarks
    # Cash
    r_cash = pd.Series(0.0, index=df_daily.index)
    exp_cash = pd.Series(0.0, index=df_daily.index)
    strategies["Cash"] = ([], r_cash, exp_cash)

    # Buy & Hold (1.0x QQQ)
    strategies["Buy_And_Hold"] = ([], r_qqq, exp_qqq)

    # Exposure-Matched QQQ (matching Donchian 15d avg exposure ~ 0.55x)
    avg_exp_dc15 = float(exp_dc15.mean())
    r_matched = avg_exp_dc15 * r_qqq
    exp_matched = pd.Series(avg_exp_dc15, index=df_daily.index)
    strategies["Exposure_Matched_QQQ"] = ([], r_matched, exp_matched)

    # Compute Metrics Table
    summary_rows = []
    for name, (trades, r_s, exp_s) in strategies.items():
        m = compute_daily_statistics(name, trades, r_s, exp_s, r_qqq)
        ci_str = f"[{m.sharpe_ci_lo:.2f}, {m.sharpe_ci_hi:.2f}]"
        summary_rows.append({
            "Strategy":           m.name,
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
            "Costs Paid (bps)":   f"{m.total_cost_bps:.1f}",
            "Beta":               m.beta,
            "Jensen Alpha (%/yr)":f"{m.alpha_ann_pct:+.2f}%",
            "Alpha t-stat":       f"{m.alpha_tstat:+.2f}",
            "Alpha p-val":        f"{m.alpha_pval:.4f}",
            "R2":                 m.r2,
            "Info Ratio":         f"{m.info_ratio:+.2f}",
        })

    df_summary = pd.DataFrame(summary_rows)

    # Yearly breakdown table
    years = sorted(df_daily.index.year.unique())
    yearly_rows = []
    for yr in years:
        mask = df_daily.index.year == yr
        if mask.sum() < 20:
            continue
        r_qqq_yr = r_qqq[mask]
        qqq_yr_cagr = (np.exp(r_qqq_yr.sum()) ** (252 / len(r_qqq_yr)) - 1.0) * 100.0

        row = {"Year": yr, "QQQ B&H": f"{qqq_yr_cagr:+.1f}%"}
        for sname in ["Donchian_15d_Breakout", "Donchian_20_10_Turtle", "SMA_200d_Trend", "Dual_SMA_50_200"]:
            _, r_s, exp_s = strategies[sname]
            r_s_yr = r_s[mask]
            exp_yr = exp_s[mask].mean()
            s_cagr = (np.exp(r_s_yr.sum()) ** (252 / len(r_s_yr)) - 1.0) * 100.0
            row[f"{sname} CAGR"] = f"{s_cagr:+.1f}%"
            row[f"{sname} Exp"] = f"{exp_yr:.2f}x"
        yearly_rows.append(row)

    df_yearly = pd.DataFrame(yearly_rows)

    # Save outputs to results
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    df_summary.to_csv(out_dir / "daily_trend_following_summary.csv", index=False)
    df_yearly.to_csv(out_dir / "daily_trend_following_yearly.csv", index=False)

    for sname in ["Donchian_15d_Breakout", "Donchian_20_10_Turtle", "SMA_200d_Trend", "Dual_SMA_50_200"]:
        tr_list, _, _ = strategies[sname]
        if tr_list:
            pd.DataFrame([vars(t) for t in tr_list]).to_csv(out_dir / f"daily_trades_{sname.lower()}.csv", index=False)

    print("\n" + "=" * 135)
    print("  MATS DAILY TREND FOLLOWING EVALUATION ON QQQ (2016-2026, ~10.8 YEARS)")
    print("=" * 135)
    print(df_summary.to_string(index=False))
    print("=" * 135)

    print("\n" + "=" * 135)
    print("  YEAR-BY-YEAR PERFORMANCE BREAKDOWN")
    print("=" * 135)
    print(df_yearly.to_string(index=False))
    print("=" * 135)

    return df_summary, df_yearly


if __name__ == "__main__":
    run_daily_trend_following_evaluation()

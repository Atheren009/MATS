"""
selfimprove/walkforward_strategies.py
=====================================
Purged expanding-window walk-forward evaluation of the candidate strategy suite
on QQQ 15-minute bars.

Strategies evaluated:
1. EMA Momentum Baseline (EMA 9/21 cross + EMA 200 trend filter + volume/body + HMM trending)
2. Intraday Momentum (2-bar lagged log return momentum, session filtered)
3. Opening Range Breakout (30-min opening range breakout, 10:00-14:30 session filter, 1 trade/day)
4. Time-of-Day Baseline (training-fitted bucket means, causal test signals)
5. Cash Benchmark (100% flat, zero return, zero cost, zero exposure)
6. Buy & Hold Benchmark (100% long regular session bars, zero turnover)

Rigorous guards:
- Strictly causal: decision at bar t close -> fill at bar t+1 open.
- Position sizing: maximum gross exposure capped at 1.0x equity at all times.
- Zero lookahead: HMM and TOD baselines fitted ONLY on each block's purged training slice.
- Purge + embargo: 12 bars (3 hours) dropped before val/test boundaries.
- Consistent accounting: 1.5 bps per-side cost (3.0 bps round-trip) on all active trades.
- Holdout guard: last 6 months (May 2026 - Oct 2026) are locked and completely untouched.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfimprove.config import (
    COST_BPS_PER_SIDE,
    ATR_PERIOD,
    ATR_STOP_MULT,
    H_BARS,
    EMBARGO,
    HOLDOUT_MONTHS,
    MIN_TRAIN_MONTHS,
    WF_TEST_BLOCK_MONTHS,
    WF_INNER_VAL_MONTHS,
    PERIODS_PER_YEAR,
    GLOBAL_SEED,
)
ATR_TP_MULT = 3.0
from selfimprove.data import BarLoader
from selfimprove.split import compute_split, make_wf_blocks, purge_overlap, DateSplit, WFBlock
from selfimprove.features import compute_base_features
from selfimprove.strategies import (
    strategy_ema_baseline,
    strategy_intraday_momentum,
    strategy_orb,
    fit_tod_baseline,
    strategy_tod,
    strategy_cash,
)
from selfimprove.donchian_breakout import (
    compute_donchian_channels,
    strategy_donchian_breakout,
    strategy_donchian_multiday,
    DC_PERIOD_HIGH,
    DC_PERIOD_LOW,
)
from ml_system.models.hmm_regime import RegimeHMM
from ml_system.data.loader import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("wf_strategies")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    strategy:    str
    block_idx:   int
    ts_enter:    pd.Timestamp
    ts_exit:     pd.Timestamp
    direction:   int           # +1 long, -1 short
    price_enter: float
    price_exit:  float
    atr_enter:   float
    exit_reason: str
    gross_ret:   float
    net_ret:     float         # after round-trip costs


@dataclass
class StrategyMetrics:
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
    deflated_sharpe:   float
    status:            str


# ---------------------------------------------------------------------------
# Discrete Trade Simulator (1.0x max gross exposure, intrabar SL/TP)
# ---------------------------------------------------------------------------

def simulate_strategy_trades(
    strategy_name: str,
    signals: pd.Series,
    df15: pd.DataFrame,
    block_idx: int,
    cost_bps: float = 1.5,
    stop_mult: float = 1.0,
    tp_mult: float = 3.0,
    max_hold_bars: int = 6,
    trailing_stop_prices: Optional[np.ndarray] = None,
    allow_overnight: bool = False,
) -> tuple[list[TradeRecord], pd.Series, pd.Series]:
    """
    Simulates trades with:
    - Causal next-bar entry (signal at t -> entry at t+1 open)
    - 1.0x equity max gross exposure
    - Intrabar SL / TP evaluation
    - Session-end / horizon / block boundary flattening
    - Overnight gap risk handling when allow_overnight=True
    - 1.5 bps per side cost deduction

    Returns (trades, bar_returns, bar_exposure).
    """
    n = len(df15)
    cost_frac = cost_bps * 1e-4

    trades: list[TradeRecord] = []
    bar_returns = pd.Series(0.0, index=df15.index)
    bar_exposure = pd.Series(0.0, index=df15.index)

    close_arr = df15["close"].values
    open_arr  = df15["open"].values
    high_arr  = df15["high"].values
    low_arr   = df15["low"].values
    atr_arr   = df15.get("atr14", pd.Series(close_arr * 0.005, index=df15.index)).values

    et = df15.index.tz_convert("US/Eastern")
    hhmm = et.hour * 100 + et.minute

    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_atr = 0.0
    pos_ts_enter = None
    stop_price = 0.0
    tp_price = 0.0

    for t in range(n):
        # 1. If currently in position, evaluate intrabar exit or horizon exit
        if in_pos:
            bar_exposure.iloc[t] = 1.0
            bars_held = t - pos_entry_idx
            curr_low = low_arr[t]
            curr_high = high_arr[t]

            # Update trailing stop if a dynamic channel series is provided
            if trailing_stop_prices is not None:
                ts_val = trailing_stop_prices[t]
                if not np.isnan(ts_val):
                    stop_price = ts_val
            exit_hit = False
            exit_price = open_arr[t]
            exit_reason = ""

            # Check SL and TP (accounting for overnight gaps if allow_overnight)
            if pos_dir == 1:
                if allow_overnight and open_arr[t] <= stop_price:
                    exit_price = open_arr[t]
                    exit_reason = "sl_gap"
                    exit_hit = True
                elif curr_low <= stop_price:
                    exit_price = stop_price
                    exit_reason = "sl"
                    exit_hit = True
                elif curr_high >= tp_price:
                    exit_price = tp_price
                    exit_reason = "tp"
                    exit_hit = True
            else:  # short
                if allow_overnight and open_arr[t] >= stop_price:
                    exit_price = open_arr[t]
                    exit_reason = "sl_gap"
                    exit_hit = True
                elif curr_high >= stop_price:
                    exit_price = stop_price
                    exit_reason = "sl"
                    exit_hit = True
                elif curr_low <= tp_price:
                    exit_price = tp_price
                    exit_reason = "tp"
                    exit_hit = True

            # Check EOD (15:45 / 16:00 ET), block end, or horizon
            if not exit_hit:
                if not allow_overnight and hhmm[t] >= 1545:
                    exit_price = close_arr[t]
                    exit_reason = "eod"
                    exit_hit = True
                elif allow_overnight and t == n - 1:
                    exit_price = close_arr[t]
                    exit_reason = "block_end"
                    exit_hit = True
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[t]
                    exit_reason = "horizon"
                    exit_hit = True

            if exit_hit:
                gross_ret = pos_dir * np.log(exit_price / pos_entry_price)
                net_ret = gross_ret - 2 * cost_frac  # entry + exit

                # Bar-level return: only this bar's contribution (avoid double-
                # counting MTM already booked on held bars).  Costs deducted here.
                if bars_held == 0:
                    prev_ref = pos_entry_price          # entry bar
                else:
                    prev_ref = close_arr[t - 1]         # subsequent bars
                last_bar_gross = pos_dir * np.log(exit_price / prev_ref)
                bar_returns.iloc[t] = last_bar_gross - 2 * cost_frac

                trades.append(TradeRecord(
                    strategy    = strategy_name,
                    block_idx   = block_idx,
                    ts_enter    = pos_ts_enter,
                    ts_exit     = df15.index[t],
                    direction   = pos_dir,
                    price_enter = round(pos_entry_price, 2),
                    price_exit  = round(exit_price, 2),
                    atr_enter   = round(pos_atr, 4),
                    exit_reason = exit_reason,
                    gross_ret   = gross_ret,
                    net_ret     = net_ret,
                ))
                in_pos = False
                pos_dir = 0
            else:
                # Still holding during bar t: compute bar-level mark-to-market
                prev_price = open_arr[t] if bars_held == 0 else close_arr[t - 1]
                bar_ret = pos_dir * np.log(close_arr[t] / prev_price)
                bar_returns.iloc[t] = bar_ret

        # 2. Check for new entry signal (only if currently flat, before 15:15 ET)
        if not in_pos and t < n - 1 and hhmm[t] <= 1515:
            sig = signals.iloc[t]
            if sig != 0:
                # Enter at next bar open (t+1)
                in_pos = True
                pos_dir = int(sig)
                pos_entry_price = open_arr[t + 1]
                pos_entry_idx = t + 1
                pos_atr = max(atr_arr[t], pos_entry_price * 0.001)
                pos_ts_enter = df15.index[t + 1]

                if trailing_stop_prices is not None:
                    # Donchian-style: initial stop from channel; no fixed TP
                    ts_val = trailing_stop_prices[t + 1]
                    stop_price = ts_val if not np.isnan(ts_val) else (
                        pos_entry_price - stop_mult * pos_atr)
                    tp_price = pos_entry_price * 100.0   # effectively no TP
                elif pos_dir == 1:
                    stop_price = pos_entry_price - stop_mult * pos_atr
                    tp_price   = pos_entry_price + tp_mult * pos_atr
                else:
                    stop_price = pos_entry_price + stop_mult * pos_atr
                    tp_price   = pos_entry_price - tp_mult * pos_atr

    return trades, bar_returns, bar_exposure


# ---------------------------------------------------------------------------
# Continuous Benchmarks (Buy & Hold and Cash)
# ---------------------------------------------------------------------------

def simulate_buy_and_hold(df15: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1.0x equity long on every regular-session bar, zero turnover cost."""
    bar_lr = np.log(df15["close"] / df15["close"].shift(1)).fillna(0.0)
    exposure = pd.Series(1.0, index=df15.index)
    return bar_lr, exposure


def simulate_cash(df15: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """100% cash / flat at all times."""
    bar_lr = pd.Series(0.0, index=df15.index)
    exposure = pd.Series(0.0, index=df15.index)
    return bar_lr, exposure


def simulate_exposure_matched_qqq(
    df15: pd.DataFrame,
    target_exposure: float = 0.243,
) -> tuple[pd.Series, pd.Series]:
    """Passive QQQ buy-and-hold scaled by target_exposure (e.g. 0.243x) with zero turnover cost."""
    bar_lr = np.log(df15["close"] / df15["close"].shift(1)).fillna(0.0)
    matched_lr = target_exposure * bar_lr
    exposure = pd.Series(target_exposure, index=df15.index)
    return matched_lr, exposure



# ---------------------------------------------------------------------------
# Statistical Metric Computations
# ---------------------------------------------------------------------------

def compute_statistics(
    name: str,
    trades: list[TradeRecord],
    bar_returns: pd.Series,
    bar_exposure: pd.Series,
    n_benchmark_trials: int = 6,
    ppy: int = PERIODS_PER_YEAR,
) -> StrategyMetrics:
    """Computes full statistical suite across out-of-sample walk-forward results."""
    r = bar_returns.values
    r = r[np.isfinite(r)]
    n_bars = len(r)

    # 1. Trade-level statistics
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
        win_rate = 0.0
        profit_factor = 0.0
        net_expectancy_bps = 0.0

    # 2. Bar-level & Equity Curve statistics
    if n_bars < 2 or r.std() == 0:
        return StrategyMetrics(
            name=name, total_trades=n_trades, wins=wins, losses=losses,
            win_rate=win_rate, profit_factor=profit_factor,
            net_expectancy_bps=net_expectancy_bps, cagr=0.0, sharpe=0.0,
            sharpe_ci_lo=0.0, sharpe_ci_hi=0.0, sortino=0.0, max_drawdown_pct=0.0,
            avg_gross_exposure=float(bar_exposure.mean()), total_cost_bps=0.0,
            deflated_sharpe=0.0, status="FAIL"
        )

    # Annualized Sharpe
    sr = float(r.mean() / r.std() * np.sqrt(ppy))

    # Annualized Sortino (downside deviation)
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

    # Average Gross Exposure
    avg_exposure = float(bar_exposure.mean())

    # Total Costs
    cost_frac = COST_BPS_PER_SIDE.get("QQQ", 1.5) * 1e-4
    total_cost_bps = float(n_trades * 2 * cost_frac * 10000.0)

    # Stationary/Block Bootstrap CI on Sharpe (block size = 26 bars = 1 trading day)
    block_size = 26
    n_boot = 1000
    rng = np.random.default_rng(GLOBAL_SEED)
    boot_sharpes = np.empty(n_boot)
    n_blocks = int(np.ceil(n_bars / block_size))

    for b in range(n_boot):
        starts = rng.integers(0, max(n_bars - block_size, 1), size=n_blocks)
        sample = np.concatenate([r[s: s + block_size] for s in starts])[:n_bars]
        s_std = sample.std()
        boot_sharpes[b] = (sample.mean() / s_std * np.sqrt(ppy)) if s_std > 0 else 0.0

    ci_lo = float(np.percentile(boot_sharpes, 2.5))
    ci_hi = float(np.percentile(boot_sharpes, 97.5))

    # Deflated Sharpe Ratio (Bailey & López de Prado, 2014)
    # Corrects for multiple testing across K candidate strategy trials
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurtosis()) + 3.0  # Pearson kurtosis

    # Expected maximum Sharpe under null of K independent tests
    euler_mascheroni = 0.5772156649
    if n_benchmark_trials > 1:
        e_max_sr = ((1 - euler_mascheroni) * norm.ppf(1 - 1.0 / n_benchmark_trials)
                    + euler_mascheroni * norm.ppf(1 - 1.0 / (n_benchmark_trials * np.e)))
    else:
        e_max_sr = 0.0

    sr_annual = sr
    sr_bar = r.mean() / r.std()
    denom = np.sqrt(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2))
    denom = max(denom, 1e-6)

    # Test statistic Z
    z = (sr_bar - e_max_sr / np.sqrt(ppy)) * np.sqrt(n_bars - 1) / denom
    dsr = float(norm.cdf(z))

    status = "VALIDATED" if (sr > 0 and ci_lo > 0 and dsr > 0.95) else "REJECTED"

    return StrategyMetrics(
        name               = name,
        total_trades       = n_trades,
        wins               = wins,
        losses             = losses,
        win_rate           = round(win_rate, 1),
        profit_factor      = round(profit_factor, 2),
        net_expectancy_bps = round(net_expectancy_bps, 2),
        cagr               = round(cagr, 2),
        sharpe             = round(sr, 2),
        sharpe_ci_lo       = round(ci_lo, 2),
        sharpe_ci_hi       = round(ci_hi, 2),
        sortino            = round(sortino, 2),
        max_drawdown_pct   = round(max_dd, 2),
        avg_gross_exposure = round(avg_exposure, 3),
        total_cost_bps     = round(total_cost_bps, 1),
        deflated_sharpe    = round(dsr, 3),
        status             = status,
    )


# ---------------------------------------------------------------------------
# Main Walk-Forward Execution Engine
# ---------------------------------------------------------------------------

def run_walkforward_analysis(
    csv_path: Optional[str] = "Price Feed/QQQ_15min_2018-2026.csv",
    symbol: str = "QQQ",
) -> tuple[dict[str, StrategyMetrics], pd.DataFrame]:
    """
    Executes expanding walk-forward out-of-sample evaluation across all 82 blocks.
    Strictly causal, zero holdout leakage, dynamic 1.0x sizing, purged training.
    """
    path = Path(csv_path) if csv_path else None
    loader = BarLoader(symbol, csv_path=path)

    # 1. Load full bars for split calculation
    df_all = loader.load_all_unsafe()
    split: DateSplit = compute_split({symbol: df_all.index})

    # 2. Load dev bars only (holdout guard enforced)
    df_dev = loader.load_dev(split.holdout_cutoff)
    log.info("Development period: %s to %s (%d regular-session bars)",
             df_dev.index[0].date(), df_dev.index[-1].date(), len(df_dev))
    log.info("Frozen holdout period: %s to %s (%d bars) [LOCKED]",
             split.holdout_cutoff.date(), df_all.index[-1].date(), len(df_all) - len(df_dev))

    # 3. Generate walk-forward blocks
    blocks = make_wf_blocks(split, df_dev.index)
    log.info("Generated %d walk-forward expanding blocks", len(blocks))

    # 4. Compute causal base features on dev bars
    base_feat = compute_base_features(df_dev)

    # Storage for out-of-sample concatenation
    strat_names = [
        "EMA_Baseline",
        "Intraday_Momentum",
        "Opening_Range_Breakout",
        "Time_Of_Day_Baseline",
        "Donchian_Breakout",
        "Donchian_Multiday",
        "Cash",
        "Buy_And_Hold",
        "Exposure_Matched_QQQ",
    ]

    # Pre-compute Donchian channels on full dev data (causal, no leakage)
    dc_upper_all, dc_lower_all = compute_donchian_channels(
        base_feat, DC_PERIOD_HIGH, DC_PERIOD_LOW
    )
    all_trades: dict[str, list[TradeRecord]] = {s: [] for s in strat_names}
    all_bar_returns: dict[str, list[pd.Series]] = {s: [] for s in strat_names}
    all_bar_exposure: dict[str, list[pd.Series]] = {s: [] for s in strat_names}
    all_regimes: list[pd.Series] = []

    t0 = time.perf_counter()
    log.info("Starting out-of-sample walk-forward execution across %d blocks...", len(blocks))

    for idx, blk in enumerate(blocks):
        # A. Slice purged training data
        raw_train_idx = base_feat.index[
            (base_feat.index >= blk.train_start) & (base_feat.index < blk.val_start)
        ]
        purged_train_idx = purge_overlap(
            raw_train_idx, blk.val_start, h_bars=H_BARS, embargo=EMBARGO
        )
        train_df = base_feat.loc[purged_train_idx]

        # B. Slice test block
        test_df = base_feat[
            (base_feat.index >= blk.test_start) & (base_feat.index < blk.test_end)
        ]
        if len(test_df) < 5:
            continue

        # C. Learned model fitting on training slice ONLY
        # 1. HMM fitting on purged training window
        dl = DataLoader(symbol)
        train_feats = dl.compute_features(train_df)
        test_feats = dl.compute_features(test_df)

        try:
            hmm = RegimeHMM(n_states=4, symbol=symbol)
            hmm.fit(train_feats)
            hmm_predictor = lambda df: hmm.predict(df)
            blk_regimes = hmm.predict(test_feats)
        except Exception:
            hmm_predictor = None
            blk_regimes = pd.Series("unknown", index=test_df.index)
        all_regimes.append(blk_regimes)

        # 2. TOD baseline fitting on training window only
        tod_bucket_means = fit_tod_baseline(train_df, h=H_BARS)

        # D. Signal Generation on out-of-sample test block
        s_ema  = strategy_ema_baseline(test_feats, hmm_predict=hmm_predictor)
        s_mom  = strategy_intraday_momentum(test_df)
        s_orb  = strategy_orb(test_df)
        s_tod  = strategy_tod(test_df, tod_bucket_means)
        s_cash = strategy_cash(test_df)

        # Donchian signals — channels are sliced from pre-computed dev-wide series
        dc_upper_test = dc_upper_all.reindex(test_df.index)
        dc_lower_test = dc_lower_all.reindex(test_df.index)
        s_don, don_trailing = strategy_donchian_breakout(
            test_df, dc_upper_test, dc_lower_test
        )
        s_don_md, don_trailing_md = strategy_donchian_multiday(
            test_df, dc_upper_test, dc_lower_test
        )

        # Align test signals to test_df index
        s_ema     = s_ema.reindex(test_df.index, fill_value=0)
        s_mom     = s_mom.reindex(test_df.index, fill_value=0)
        s_orb     = s_orb.reindex(test_df.index, fill_value=0)
        s_tod     = s_tod.reindex(test_df.index, fill_value=0)
        s_cash    = s_cash.reindex(test_df.index, fill_value=0)
        s_don     = s_don.reindex(test_df.index, fill_value=0)
        s_don_md  = s_don_md.reindex(test_df.index, fill_value=0)

        # E. Trade simulation with 1.0x max gross exposure
        tr_ema, r_ema, exp_ema = simulate_strategy_trades(
            "EMA_Baseline", s_ema, test_df, idx, cost_bps=1.5, stop_mult=1.0, tp_mult=3.0, max_hold_bars=8
        )
        tr_mom, r_mom, exp_mom = simulate_strategy_trades(
            "Intraday_Momentum", s_mom, test_df, idx, cost_bps=1.5, stop_mult=1.0, tp_mult=2.0, max_hold_bars=6
        )
        tr_orb, r_orb, exp_orb = simulate_strategy_trades(
            "Opening_Range_Breakout", s_orb, test_df, idx, cost_bps=1.5, stop_mult=1.0, tp_mult=2.0, max_hold_bars=12
        )
        tr_tod, r_tod, exp_tod = simulate_strategy_trades(
            "Time_Of_Day_Baseline", s_tod, test_df, idx, cost_bps=1.5, stop_mult=1.0, tp_mult=2.0, max_hold_bars=6
        )
        tr_don, r_don, exp_don = simulate_strategy_trades(
            "Donchian_Breakout", s_don, test_df, idx, cost_bps=1.5,
            stop_mult=1.0, tp_mult=3.0, max_hold_bars=26,
            trailing_stop_prices=don_trailing,
            allow_overnight=False,
        )
        tr_don_md, r_don_md, exp_don_md = simulate_strategy_trades(
            "Donchian_Multiday", s_don_md, test_df, idx, cost_bps=1.5,
            stop_mult=1.0, tp_mult=3.0, max_hold_bars=130,
            trailing_stop_prices=don_trailing_md,
            allow_overnight=True,
        )

        r_cash, exp_cash = simulate_cash(test_df)
        r_bnh,  exp_bnh  = simulate_buy_and_hold(test_df)
        r_mat,  exp_mat  = simulate_exposure_matched_qqq(test_df, target_exposure=0.243)

        # Store results
        all_trades["EMA_Baseline"].extend(tr_ema)
        all_trades["Intraday_Momentum"].extend(tr_mom)
        all_trades["Opening_Range_Breakout"].extend(tr_orb)
        all_trades["Time_Of_Day_Baseline"].extend(tr_tod)
        all_trades["Donchian_Breakout"].extend(tr_don)
        all_trades["Donchian_Multiday"].extend(tr_don_md)

        all_bar_returns["EMA_Baseline"].append(r_ema)
        all_bar_returns["Intraday_Momentum"].append(r_mom)
        all_bar_returns["Opening_Range_Breakout"].append(r_orb)
        all_bar_returns["Time_Of_Day_Baseline"].append(r_tod)
        all_bar_returns["Donchian_Breakout"].append(r_don)
        all_bar_returns["Donchian_Multiday"].append(r_don_md)
        all_bar_returns["Cash"].append(r_cash)
        all_bar_returns["Buy_And_Hold"].append(r_bnh)
        all_bar_returns["Exposure_Matched_QQQ"].append(r_mat)

        all_bar_exposure["EMA_Baseline"].append(exp_ema)
        all_bar_exposure["Intraday_Momentum"].append(exp_mom)
        all_bar_exposure["Opening_Range_Breakout"].append(exp_orb)
        all_bar_exposure["Time_Of_Day_Baseline"].append(exp_tod)
        all_bar_exposure["Donchian_Breakout"].append(exp_don)
        all_bar_exposure["Donchian_Multiday"].append(exp_don_md)
        all_bar_exposure["Cash"].append(exp_cash)
        all_bar_exposure["Buy_And_Hold"].append(exp_bnh)
        all_bar_exposure["Exposure_Matched_QQQ"].append(exp_mat)

    elapsed = time.perf_counter() - t0
    log.info("Walk-forward execution complete in %.1f seconds across %d blocks.", elapsed, len(blocks))

    # 5. Concatenate full out-of-sample series & compute statistics
    metrics_summary: dict[str, StrategyMetrics] = {}
    table_rows = []

    for name in strat_names:
        full_rets = pd.concat(all_bar_returns[name]).sort_index()
        full_exp  = pd.concat(all_bar_exposure[name]).sort_index()
        trades    = all_trades[name]

        m = compute_statistics(name, trades, full_rets, full_exp, n_benchmark_trials=len(strat_names))
        metrics_summary[name] = m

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
            "Costs Paid (bps)":   f"{m.total_cost_bps:.1f}",
            "DSR":                f"{m.deflated_sharpe:.3f}",
            "Status":             m.status,
        })

    df_table = pd.DataFrame(table_rows)

    # 6. Save results to disk
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    df_table.to_csv(out_dir / "wf_strategy_comparison.csv", index=False)

    # Save detailed trade logs for active strategies
    for name in ["EMA_Baseline", "Intraday_Momentum", "Opening_Range_Breakout", "Time_Of_Day_Baseline", "Donchian_Breakout", "Donchian_Multiday"]:
        if all_trades[name]:
            t_df = pd.DataFrame([vars(t) for t in all_trades[name]])
            t_df.to_csv(out_dir / f"wf_trades_{name.lower()}.csv", index=False)

    # Save combined out-of-sample bar series (returns, exposures, and regimes)
    bar_dict = {}
    for name in strat_names:
        bar_dict[f"ret_{name}"] = pd.concat(all_bar_returns[name]).sort_index()
        bar_dict[f"exp_{name}"] = pd.concat(all_bar_exposure[name]).sort_index()
    if all_regimes:
        bar_dict["hmm_regime"] = pd.concat(all_regimes).sort_index()
    df_bars = pd.DataFrame(bar_dict)
    df_bars["qqq_close"] = df_dev["close"].reindex(df_bars.index)
    df_bars.to_csv(out_dir / "wf_bar_series.csv")
    log.info("Saved out-of-sample bar series to %s (%d bars)", out_dir / "wf_bar_series.csv", len(df_bars))

    return metrics_summary, df_table



def main():
    metrics, df_table = run_walkforward_analysis()

    print("\n" + "=" * 120)
    print("  MATS QQQ 15-MIN RESEARCH HARNESS — EXPANDING WALK-FORWARD OOS RESULTS")
    print("=" * 120)
    print(df_table.to_string(index=False))
    print("=" * 120)


if __name__ == "__main__":
    main()

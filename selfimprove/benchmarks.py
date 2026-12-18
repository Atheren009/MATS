"""
selfimprove/benchmarks.py — Phase 1 benchmark computations.

Three anchors, all run through the same data pipeline:

1. Buy-and-hold (B&H):
   Long every regular-session bar, no costs.
   Bar-level log-returns = log(close[t] / close[t-1]).

2. Trailing-vol-managed (TVM):
   exposure[t] = clip(VOL_TARGET_ANNUAL / rvol_ann[t-1], 0, MAX_LEVERAGE_CAP)
   Applied bar-by-bar using rvol_26 (lagged 1 bar to avoid lookahead).
   Rebalance cost = COST_BPS_PER_SIDE at each daily rebalance point.

3. Random-direction null (RDN):
   Simulates Policy D timing with random ±1 direction at each entry candidate.
   Precomputed vectorized across N_SEEDS seeds — no per-seed bar loop.
   Entry candidates: every H_BARS-th bar that is at least H_BARS+1 bars
   from session end (same rule as Policy D).

Statistics per benchmark:
   Sharpe (annualized), max drawdown, CAGR, 95% CI on Sharpe
   via day-clustered block bootstrap (block = 1 trading day = 26 bars).

All results written to OUTPUT_DIR/<symbol>_phase1.json.
Resume-safe: skip if output file already exists.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    COST_BPS_PER_SIDE, H_BARS, MAX_LEVERAGE_CAP, VOL_TARGET_ANNUAL,
    PERIODS_PER_YEAR, BOOTSTRAP_SEEDS, BLOCK_BOOTSTRAP_N, BLOCK_SIZE_BARS,
    OUTPUT_DIR, GLOBAL_SEED,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core stats helper
# ---------------------------------------------------------------------------

def bar_stats(
    bar_returns: np.ndarray,
    periods_per_year: int = PERIODS_PER_YEAR,
    n_bootstrap: int = BLOCK_BOOTSTRAP_N,
    block_size: int = BLOCK_SIZE_BARS,
    ci_level: float = 0.95,
) -> dict:
    """
    Compute Sharpe, max-drawdown, CAGR and day-clustered bootstrap CI on Sharpe.
    bar_returns: 1-D array of per-bar log-returns.
    """
    r = np.asarray(bar_returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)

    if n < 2 or r.std() == 0:
        return {
            "n_bars": n, "sharpe": np.nan, "sharpe_ci_lo": np.nan,
            "sharpe_ci_hi": np.nan, "max_dd": np.nan, "cagr": np.nan,
        }

    # Sharpe
    sr = (r.mean() / r.std()) * np.sqrt(periods_per_year)

    # Max drawdown on cumulative log-returns
    cum  = np.cumsum(r)
    peak = np.maximum.accumulate(cum)
    dd   = np.exp(peak) - np.exp(cum)   # in notional units
    max_dd = float(dd.max())

    # CAGR
    total_years = n / periods_per_year
    cagr = float(np.exp(r.sum()) ** (1 / max(total_years, 1e-6)) - 1)

    # Day-clustered bootstrap CI on Sharpe
    if n < block_size * 2:
        ci_lo, ci_hi = np.nan, np.nan
    else:
        rng         = np.random.default_rng(GLOBAL_SEED)
        boot_sharpes = np.empty(n_bootstrap)
        n_blocks     = int(np.ceil(n / block_size))
        for i in range(n_bootstrap):
            starts = rng.integers(0, max(n - block_size, 1), size=n_blocks)
            sample = np.concatenate([r[s: s + block_size] for s in starts])[:n]
            if sample.std() == 0:
                boot_sharpes[i] = 0.0
            else:
                boot_sharpes[i] = (sample.mean() / sample.std()) * np.sqrt(periods_per_year)
        alpha  = (1 - ci_level) / 2
        ci_lo  = float(np.quantile(boot_sharpes, alpha))
        ci_hi  = float(np.quantile(boot_sharpes, 1 - alpha))

    return {
        "n_bars":       n,
        "sharpe":       round(float(sr), 4),
        "sharpe_ci_lo": round(ci_lo, 4) if np.isfinite(ci_lo) else None,
        "sharpe_ci_hi": round(ci_hi, 4) if np.isfinite(ci_hi) else None,
        "max_dd":       round(max_dd, 6),
        "cagr":         round(cagr, 4),
    }


# ---------------------------------------------------------------------------
# 1. Buy-and-hold
# ---------------------------------------------------------------------------

def benchmark_buy_and_hold(feat: pd.DataFrame) -> dict:
    """
    Long every regular-session bar, zero costs (best-case anchor).
    Returns bar_returns array and stats dict.
    """
    r = np.log(feat["close"] / feat["close"].shift(1)).fillna(0.0).values
    stats = bar_stats(r)
    log.info("B&H: Sharpe=%.3f  MaxDD=%.4f  CAGR=%.3f",
             stats["sharpe"] or 0, stats["max_dd"] or 0, stats["cagr"] or 0)
    return {"bar_returns": r.tolist(), "stats": stats}


# ---------------------------------------------------------------------------
# 2. Trailing-vol-managed (TVM)
# ---------------------------------------------------------------------------

def benchmark_trailing_vol(
    feat: pd.DataFrame,
    symbol: str,
    rvol_col: str = "rvol_26",
) -> dict:
    """
    Trailing-volatility-targeted exposure using lagged rvol_26.
    Rebalance cost charged once per session-day.
    """
    cost_bps  = COST_BPS_PER_SIDE.get(symbol, 1.5)
    cost_frac = cost_bps * 1e-4

    rvol_ann   = feat[rvol_col].shift(1) * np.sqrt(PERIODS_PER_YEAR)
    rvol_ann   = rvol_ann.replace(0, np.nan).ffill().fillna(0.01)
    exposure   = (VOL_TARGET_ANNUAL / rvol_ann).clip(0, MAX_LEVERAGE_CAP)

    bar_lr     = np.log(feat["close"] / feat["close"].shift(1)).fillna(0.0)
    weighted   = exposure.shift(1).fillna(1.0) * bar_lr

    # Charge rebalance cost at the first bar of each day
    et        = feat.index.tz_convert("US/Eastern")
    dates     = np.array(et.date)
    day_start = np.concatenate([[True], dates[1:] != dates[:-1]])
    rebal_cost = np.where(day_start, cost_frac, 0.0)

    net_r = (weighted - rebal_cost).values

    stats = bar_stats(net_r)
    log.info("TVM: Sharpe=%.3f  MaxDD=%.4f  CAGR=%.3f",
             stats["sharpe"] or 0, stats["max_dd"] or 0, stats["cagr"] or 0)
    return {"bar_returns": net_r.tolist(), "stats": stats}


# ---------------------------------------------------------------------------
# 3. Random-direction null (RDN) — vectorized over 500 seeds
# ---------------------------------------------------------------------------

def _entry_candidates(feat: pd.DataFrame) -> np.ndarray:
    """
    Return iloc indices of valid Policy D entry candidates:
      - Not within H_BARS+1 bars of session end on that day.
      - Spaced H_BARS apart (one trade at a time, non-overlapping).
    """
    from .config import SESSION_END_ET

    et     = feat.index.tz_convert("US/Eastern")
    eod_hm = SESSION_END_ET[0] * 100 + SESSION_END_ET[1]   # 1600
    n      = len(feat)

    candidates = []
    t = 0
    while t < n - H_BARS:
        hm    = et[t].hour * 100 + et[t].minute
        today = et[t].date()
        # Count bars remaining in session
        bars_left = sum(
            1 for i in range(t, min(t + H_BARS + 2, n))
            if et[i].date() == today and (et[i].hour * 100 + et[i].minute) < eod_hm
        )
        if bars_left >= H_BARS + 1:
            candidates.append(t)
            t += H_BARS   # skip to next non-overlapping window
        else:
            t += 1
    return np.array(candidates, dtype=int)


def benchmark_random_direction(
    feat:   pd.DataFrame,
    symbol: str,
    n_seeds: int = BOOTSTRAP_SEEDS,
) -> dict:
    """
    Random-direction null: at each entry candidate, flip a fair coin for
    direction.  Exit at H_BARS.  Cost = 2 × cost_bps (entry + exit).

    Vectorized: compute forward returns at all candidates once, then
    multiply by random direction matrix (n_seeds × n_candidates).

    Returns per-seed Sharpe distribution and aggregate stats.
    """
    cost_bps  = COST_BPS_PER_SIDE.get(symbol, 1.5)
    cost_frac = 2 * cost_bps * 1e-4   # round-trip

    candidates = _entry_candidates(feat)
    n_cands    = len(candidates)

    if n_cands == 0:
        log.warning("%s RDN: no entry candidates found", symbol)
        return {"seed_sharpes": [], "stats": {}, "n_candidates": 0}

    log.info("%s RDN: %d entry candidates, %d seeds", symbol, n_cands, n_seeds)

    # Precompute forward log-returns at each candidate (fill at t+1 open, exit at t+H+1 open)
    close = feat["close"].values
    fwd_rets = np.empty(n_cands, dtype=float)
    for i, t in enumerate(candidates):
        exit_t = min(t + H_BARS, len(close) - 1)
        if t + 1 < len(close):
            fwd_rets[i] = np.log(close[exit_t] / close[t])
        else:
            fwd_rets[i] = 0.0

    # Vectorized direction matrix: (n_seeds, n_cands) of ±1
    rng        = np.random.default_rng(GLOBAL_SEED)
    directions = rng.integers(0, 2, size=(n_seeds, n_cands)) * 2 - 1   # {-1, +1}

    # Trade P&L matrix: (n_seeds, n_cands)
    trade_pnl  = directions * fwd_rets[np.newaxis, :] - cost_frac

    # Per-seed Sharpe
    seed_sharpes = np.empty(n_seeds, dtype=float)
    for s in range(n_seeds):
        r = trade_pnl[s]
        if len(r) < 2 or r.std() == 0:
            seed_sharpes[s] = 0.0
        else:
            # Annualize: trades/year ≈ n_cands / (n_bars / PERIODS_PER_YEAR)
            n_bars     = len(feat)
            trades_per_year = n_cands / (n_bars / PERIODS_PER_YEAR)
            seed_sharpes[s] = (r.mean() / r.std()) * np.sqrt(trades_per_year)

    # Aggregate across seeds
    median_sharpe = float(np.median(seed_sharpes))
    p05 = float(np.percentile(seed_sharpes, 5))
    p95 = float(np.percentile(seed_sharpes, 95))

    # Mean trade return across all seeds (majority-side baseline accuracy)
    mean_trade_ret = float(trade_pnl.mean())
    accuracy_null  = float((trade_pnl > 0).mean())   # fraction of winning trades

    log.info(
        "%s RDN: median Sharpe=%.3f  [5%%=%.3f, 95%%=%.3f]  "
        "accuracy=%.3f  mean_ret/trade=%.5f",
        symbol, median_sharpe, p05, p95, accuracy_null, mean_trade_ret,
    )

    return {
        "n_candidates":    n_cands,
        "n_seeds":         n_seeds,
        "seed_sharpes":    seed_sharpes.tolist(),
        "median_sharpe":   round(median_sharpe, 4),
        "sharpe_p05":      round(p05, 4),
        "sharpe_p95":      round(p95, 4),
        "accuracy_null":   round(accuracy_null, 4),
        "mean_ret_per_trade": round(mean_trade_ret, 6),
    }


# ---------------------------------------------------------------------------
# Majority-side baseline accuracy (for Phase 2 direction head gate)
# ---------------------------------------------------------------------------

def majority_side_accuracy(feat: pd.DataFrame) -> float:
    """
    Fraction of valid direction labels that are the majority class.
    This is the trivially-achievable accuracy from always guessing the mode.
    """
    labels = feat["dir_label"].dropna()
    if len(labels) == 0:
        return np.nan
    majority_frac = float(labels.value_counts(normalize=True).iloc[0])
    log.info("Majority-side accuracy: %.4f", majority_frac)
    return majority_frac


# ---------------------------------------------------------------------------
# Runner — all benchmarks for one symbol, resume-safe
# ---------------------------------------------------------------------------

def run_phase1_symbol(symbol: str, feat: pd.DataFrame) -> dict:
    """
    Run all Phase 1 benchmarks for one symbol.
    Writes OUTPUT_DIR/<symbol>_phase1.json and returns the results dict.
    """
    out_path = OUTPUT_DIR / f"{symbol}_phase1.json"
    if out_path.exists():
        log.info("%s: phase1 output already exists — loading cached result", symbol)
        with open(out_path) as fh:
            return json.load(fh)

    log.info("=== Phase 1 benchmarks: %s ===", symbol)

    results = {
        "symbol": symbol,
        "n_bars": len(feat),
        "buy_and_hold":           benchmark_buy_and_hold(feat),
        "trailing_vol_managed":   benchmark_trailing_vol(feat, symbol),
        "random_direction_null":  benchmark_random_direction(feat, symbol),
        "majority_side_accuracy": majority_side_accuracy(feat),
    }

    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    log.info("%s: phase1 results written -> %s", symbol, out_path.name)

    return results

"""
scripts/phase3_selfimprove.py — Phase 3 runner.

Runs the self-improving loop for Policy V on SPY and QQQ.
Compares self-improving vs static model (Phase 2 TVM anchor) on the same dev data.
Writes results to selfimprove/output/<symbol>_phase3.json.

NOTE: Direction head is DISABLED (failed Phase 2 gate). This script only
improves the vol-targeting policy.

Negative result is valid: if no challengers are promoted, the static model
from Phase 2 is the best available, and we report that honestly.

Usage:
    python scripts/phase3_selfimprove.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase3")

import numpy as np


def bar_stats_simple(bar_returns: list[float], ppy: int) -> dict:
    """Quick Sharpe / MaxDD / CAGR from a list of bar log-returns."""
    r   = np.array(bar_returns, dtype=float)
    r   = r[np.isfinite(r)]
    n   = len(r)
    if n < 2 or r.std() == 0:
        return {"n_bars": n, "sharpe": None, "max_dd": None, "cagr": None}
    sr  = float(r.mean() / r.std() * np.sqrt(ppy))
    cum = np.cumsum(r)
    pk  = np.maximum.accumulate(cum)
    dd  = float((np.exp(pk) - np.exp(cum)).max())
    cagr = float(np.exp(r.sum()) ** (ppy / max(n, 1)) - 1)
    return {"n_bars": n, "sharpe": round(sr, 4), "max_dd": round(dd, 6), "cagr": round(cagr, 4)}


def print_phase3_table(all_results: dict, phase1_ref: dict) -> None:
    from selfimprove.config import PERIODS_PER_YEAR
    print("\n" + "=" * 78)
    print("  PHASE 3 -- SELF-IMPROVING LOOP RESULTS")
    print("=" * 78)
    print(f"  {'Symbol':<6}  {'Policy':<28}  {'Sharpe':>7}  {'MaxDD':>7}  "
          f"{'CAGR':>7}  {'Retrains':>9}  {'Promoted':>8}")
    print("  " + "-" * 74)

    for symbol, res in all_results.items():
        ppy   = PERIODS_PER_YEAR
        si_st = bar_stats_simple(res["bar_returns"], ppy)

        # Phase 1 TVM anchor for comparison
        p1  = phase1_ref.get(symbol, {})
        tvm = p1.get("trailing_vol_managed", {}).get("stats", {})

        # Self-improving Policy V
        print(f"  {symbol:<6}  {'Policy V (self-improving)':<28}  "
              f"{si_st['sharpe'] or 0:>7.3f}  {si_st['max_dd'] or 0:>7.4f}  "
              f"{si_st['cagr'] or 0:>7.3f}  "
              f"{res['n_rejects'] + res['n_promotions']:>9d}  "
              f"{res['n_promotions']:>8d}")

        # Phase 1 TVM for reference (static, no self-improving)
        print(f"  {symbol:<6}  {'TVM benchmark (static)':<28}  "
              f"{tvm.get('sharpe') or 0:>7.3f}  {tvm.get('max_dd') or 0:>7.4f}  "
              f"{tvm.get('cagr') or 0:>7.3f}  {'(Phase 1)':>9}  {'---':>8}")

    print("=" * 78)
    print("\n  Direction policy: DISABLED (failed Phase 2 gate on both symbols)")
    print("  Hard-stopped symbols (no adaptable edge):", [
        s for s, r in all_results.items() if r.get("hard_stopped")
    ] or "none")
    print("\n  PHASE 3 COMPLETE. Proceed to Phase 4 (final holdout run) when ready.")


def main() -> None:
    from selfimprove.data            import BarLoader
    from selfimprove.split           import compute_split, make_wf_blocks
    from selfimprove.features        import build_base_cache
    from selfimprove.selfimprove_loop import run_selfimprove_loop
    from selfimprove.registry        import ExperimentRegistry
    from selfimprove.config          import PERIODS_PER_YEAR

    t0      = time.perf_counter()
    symbols = ["SPY", "QQQ"]

    bars_by_sym = {s: BarLoader(s).load_all_unsafe().index for s in symbols}
    split       = compute_split(bars_by_sym)
    registry    = ExperimentRegistry()

    # Load Phase 1 results for comparison
    phase1_ref = {}
    for s in symbols:
        p1_path = ROOT / "selfimprove" / "output" / f"{s}_phase1.json"
        if p1_path.exists():
            with open(p1_path) as fh:
                phase1_ref[s] = json.load(fh)

    all_results = {}

    for symbol in symbols:
        out_path = ROOT / "selfimprove" / "output" / f"{symbol}_phase3.json"
        if out_path.exists():
            log.info("%s: phase3 output exists — loading cached", symbol)
            with open(out_path) as fh:
                all_results[symbol] = json.load(fh)
            continue

        t1        = time.perf_counter()
        loader    = BarLoader(symbol)
        dev       = loader.load_dev(split.holdout_cutoff)
        base_feat = build_base_cache(symbol, dev, force_recompute=False)
        blocks    = make_wf_blocks(split, base_feat.index)

        log.info("%s: starting self-improving loop (%d dev bars, %d WF blocks)",
                 symbol, len(base_feat), len(blocks))

        res = run_selfimprove_loop(symbol, base_feat, blocks, registry)
        all_results[symbol] = res

        # Serialize (bar_returns can be large — keep but truncate for JSON)
        save = {k: v for k, v in res.items() if k != "exposure_hist"}
        with open(out_path, "w") as fh:
            json.dump(save, fh, indent=2, default=str)

        log.info("%s done in %.1fs  promotions=%d  rejects=%d",
                 symbol, time.perf_counter() - t1,
                 res["n_promotions"], res["n_rejects"])

    print_phase3_table(all_results, phase1_ref)
    print(f"\n  Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

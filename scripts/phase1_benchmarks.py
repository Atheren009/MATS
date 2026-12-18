"""
scripts/phase1_benchmarks.py — Phase 1 runner.

Computes all three anchor benchmarks for SPY and QQQ through the
replay engine. Writes results to selfimprove/output/<symbol>_phase1.json.

Resume-safe: skips symbols with existing output files.
Target runtime: < 3 minutes for both symbols.

Usage:
    python scripts/phase1_benchmarks.py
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
log = logging.getLogger("phase1")


def load_features(symbol: str, split):
    """Load cached feature DataFrame for the dev period."""
    from selfimprove.data     import BarLoader
    from selfimprove.features import build_feature_cache
    import pandas as pd

    loader = BarLoader(symbol)
    dev    = loader.load_dev(split.holdout_cutoff)
    n      = len(dev)
    # train_mask = first 70% (for HMM fit in cache; WF blocks use precise slices in Phase 2)
    train_mask = pd.Series(
        [True] * int(0.7 * n) + [False] * (n - int(0.7 * n)),
        index=dev.index,
    )
    return build_feature_cache(symbol, dev, train_mask, force_recompute=False)


def print_summary_table(all_results: dict) -> None:
    """Print a compact results table (<= 10 rows)."""
    print("\n" + "=" * 78)
    print("  PHASE 1 — BENCHMARK SUMMARY")
    print("=" * 78)
    hdr = f"{'Symbol':<6}  {'Benchmark':<24}  {'Sharpe':>7}  {'CI 95%':>16}  {'MaxDD':>7}  {'CAGR':>7}"
    print(hdr)
    print("-" * 78)

    for symbol, res in all_results.items():
        rows = [
            ("Buy & Hold",         res["buy_and_hold"]["stats"]),
            ("Trailing Vol Mgd",   res["trailing_vol_managed"]["stats"]),
        ]
        for label, s in rows:
            ci_lo = s.get("sharpe_ci_lo")
            ci_hi = s.get("sharpe_ci_hi")
            ci_str = f"[{ci_lo:.3f},{ci_hi:.3f}]" if ci_lo is not None and ci_hi is not None else "  N/A      "
            print(
                f"{symbol:<6}  {label:<24}  "
                f"{(s.get('sharpe') or 0):>7.3f}  {ci_str:>16}  "
                f"{(s.get('max_dd') or 0):>7.4f}  {(s.get('cagr') or 0):>7.3f}"
            )

        # RDN summary
        rdn = res["random_direction_null"]
        print(
            f"{symbol:<6}  {'RDN null (500 seeds)':<24}  "
            f"{rdn.get('median_sharpe', 0):>7.3f}  "
            f"[{rdn.get('sharpe_p05', 0):.3f},{rdn.get('sharpe_p95', 0):.3f}]  "
            f"{'---':>7}  {'---':>7}  "
            f"  acc={rdn.get('accuracy_null', 0):.4f}"
        )
        print(f"        majority_side_accuracy = {res['majority_side_accuracy']:.4f}")

    print("=" * 78)
    print("\nNotes:")
    print("  - Shorting allowed, no borrow cost modeled.")
    print("  - Cost: 1.5 bps per side (equities default, stated assumption).")
    print("  - B&H: zero costs (upper bound). TVM: rebalance cost 1x at each daily open.")
    print("  - RDN: 500 seeds, vectorized. CI = [5th, 95th] percentile of seed Sharpes.")
    print("  - Phase 2 direction policy must beat RDN null to be enabled.")


def main() -> None:
    from selfimprove.data       import BarLoader
    from selfimprove.split      import compute_split
    from selfimprove.benchmarks import run_phase1_symbol

    t0      = time.perf_counter()
    symbols = ["SPY", "QQQ"]

    # Recompute split (fast, no I/O)
    bars_by_sym = {}
    for s in symbols:
        loader = BarLoader(s)
        bars_by_sym[s] = loader.load_all_unsafe().index
    split = compute_split(bars_by_sym)

    all_results = {}
    for symbol in symbols:
        t1   = time.perf_counter()
        feat = load_features(symbol, split)
        res  = run_phase1_symbol(symbol, feat)
        all_results[symbol] = res
        log.info("%s done in %.1fs", symbol, time.perf_counter() - t1)

    print_summary_table(all_results)
    print(f"\n  Total elapsed: {time.perf_counter() - t0:.1f}s")
    print("  Phase 1 complete -- proceed to Phase 2 when ready.")


if __name__ == "__main__":
    main()

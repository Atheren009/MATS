"""
scripts/phase0_scaffold.py — Phase 0 runner.

Runs:
1. All four Phase 0 tests (causality, purge, holdout guard, accounting, determinism)
2. Data load + split verification for SPY and QQQ
3. Feature cache build (writes parquet to selfimprove/cache/)
4. Prints the locked holdout cutoff date and a summary table

All steps must complete in ~5 minutes.
Resume-safe: feature caches are skipped if already present.

Usage:
    python scripts/phase0_scaffold.py
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# -- Setup path so selfimprove is importable without installation --
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase0")

# ---------------------------------------------------------------------------
# Step 0: Run pytest tests
# ---------------------------------------------------------------------------

def run_tests() -> bool:
    import subprocess
    log.info("Running Phase 0 tests…")
    venv_python = Path(ROOT) / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_python) if venv_python.exists() else sys.executable
    result = subprocess.run(
        [
            py_exe, "-m", "pytest",
            "selfimprove/tests/",
            "-v", "--tb=short",
        ],
        cwd=str(ROOT),
        capture_output=False,
    )
    passed = result.returncode == 0
    if passed:
        log.info("✓ All Phase 0 tests PASSED")
    else:
        log.error("✗ Phase 0 tests FAILED — fix before proceeding to Phase 1")
    return passed


# ---------------------------------------------------------------------------
# Step 1: Data load + split
# ---------------------------------------------------------------------------

def run_data_check() -> dict:
    from selfimprove.data  import BarLoader
    from selfimprove.split import compute_split

    symbols = ["SPY", "QQQ"]
    loaders = {s: BarLoader(s) for s in symbols}
    bars_by_sym = {}

    log.info("Loading and resampling bars…")
    for sym, loader in loaders.items():
        t0  = time.perf_counter()
        all_bars = loader.load_all_unsafe()
        bars_by_sym[sym] = all_bars.index
        log.info("  %s: %d 15-min bars in %.1fs", sym, len(all_bars),
                 time.perf_counter() - t0)

    split = compute_split(bars_by_sym)

    summary = {}
    for sym in symbols:
        dev     = loaders[sym].load_dev(split.holdout_cutoff)
        holdout_count = sum(bars_by_sym[sym] >= split.holdout_cutoff)
        summary[sym] = {
            "total_bars":   len(bars_by_sym[sym]),
            "dev_bars":     len(dev),
            "holdout_bars": holdout_count,
            "data_start":   bars_by_sym[sym].min().date(),
            "data_end":     bars_by_sym[sym].max().date(),
        }
    return {"split": split, "summary": summary}


# ---------------------------------------------------------------------------
# Step 2: Feature cache build
# ---------------------------------------------------------------------------

def build_caches(split) -> None:
    from selfimprove.data     import BarLoader
    from selfimprove.features import build_feature_cache

    symbols = ["SPY", "QQQ"]
    for sym in symbols:
        t0     = time.perf_counter()
        loader = BarLoader(sym)
        dev    = loader.load_dev(split.holdout_cutoff)

        # train_mask = first 70% of dev bars (rough — WF blocks will slice precisely)
        n          = len(dev)
        train_mask = pd.Series([True] * int(0.7 * n) + [False] * (n - int(0.7 * n)),
                               index=dev.index)

        feat = build_feature_cache(sym, dev, train_mask, force_recompute=False)
        log.info(
            "  %s features: %d rows × %d cols in %.1fs",
            sym, len(feat), len(feat.columns), time.perf_counter() - t0,
        )


# ---------------------------------------------------------------------------
# Step 3: WF block summary
# ---------------------------------------------------------------------------

def print_wf_summary(split) -> None:
    from selfimprove.data  import BarLoader
    from selfimprove.split import make_wf_blocks

    # Use SPY bars as the reference index for WF blocks
    loader = BarLoader("SPY")
    dev    = loader.load_dev(split.holdout_cutoff)
    blocks = make_wf_blocks(split, dev.index)

    print(f"\n{'='*72}")
    print(f"  WALK-FORWARD BLOCKS ({len(blocks)} total)")
    print(f"{'='*72}")
    print(f"{'Blk':>3}  {'Train start':12}  {'Train end':10}  "
          f"{'Val start':10}  {'Test start':10}  {'Test end':10}")
    print("-" * 72)
    for i, b in enumerate(blocks[:10]):   # show first 10
        print(f"{i:3d}  {str(b.train_start.date()):12}  {str(b.train_end.date()):10}  "
              f"{str(b.val_start.date()):10}  {str(b.test_start.date()):10}  "
              f"{str(b.test_end.date()):10}")
    if len(blocks) > 10:
        print(f"  … ({len(blocks) - 10} more blocks)")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 72)
    print("  PHASE 0 — SCAFFOLDING AND TESTS")
    print("=" * 72)

    t_start = time.perf_counter()

    # 1. Tests
    all_passed = run_tests()

    # 2. Data check (runs regardless, so we can report even on test failure)
    result  = run_data_check()
    split   = result["split"]
    summary = result["summary"]

    print("\n+-- DATA SUMMARY " + "-" * 46 + "+")
    for sym, info in summary.items():
        print(f"|  {sym:5s}  total={info['total_bars']:5d}  "
              f"dev={info['dev_bars']:5d}  holdout={info['holdout_bars']:5d}  "
              f"{info['data_start']} - {info['data_end']}  |")
    print("+" + "-" * 62 + "+")


    # 3. Feature caches
    log.info("Building feature caches…")
    build_caches(split)

    # 4. WF blocks
    print_wf_summary(split)

    elapsed = time.perf_counter() - t_start
    print(f"\n  Total elapsed: {elapsed:.1f}s")

    if not all_passed:
        print("\n  [FAIL] PHASE 0 FAILED -- all tests must pass before Phase 1")
        sys.exit(1)
    else:
        print("\n  [OK] PHASE 0 COMPLETE -- proceed to Phase 1")
        print(f"  Holdout cutoff (LOCKED): {split.holdout_cutoff.date()}")


if __name__ == "__main__":
    main()

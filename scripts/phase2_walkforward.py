"""
scripts/phase2_walkforward.py — Phase 2 runner.

Runs purged expanding-window walk-forward for SPY and QQQ.
Reports head pass/fail with CIs. Writes results to
selfimprove/output/<symbol>_phase2.json.

STOP after reporting — waits for confirmation before Phase 3.

Usage:
    python scripts/phase2_walkforward.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase2")


def _to_json(obj):
    """Make dataclass / numpy types JSON-serializable."""
    import numpy as np
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_json(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (np.floating, float)):
        return None if (obj is None or (isinstance(obj, float) and np.isnan(obj))) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def load_base_features(symbol: str, split) -> "pd.DataFrame":
    import pandas as pd
    from selfimprove.data     import BarLoader
    from selfimprove.features import build_base_cache

    loader = BarLoader(symbol)
    dev    = loader.load_dev(split.holdout_cutoff)
    return build_base_cache(symbol, dev, force_recompute=False)


def print_phase2_table(all_results: dict) -> None:
    print("\n" + "=" * 78)
    print("  PHASE 2 -- WALK-FORWARD RESULTS  (STOP GATE)")
    print("=" * 78)

    for symbol, res in all_results.items():
        vh = res["vol_head"]
        dh = res["dir_head"]
        print(f"\n  {symbol}  ({res['n_blocks']} WF blocks, "
              f"{res['vol_blocks']} vol / {res['dir_blocks']} dir)")
        print(f"  {'Head':<10} {'Metric':>8}  {'CI 95%':>18}  {'Pass?':>6}  Reason")
        print("  " + "-" * 74)

        # Vol head
        ci_v = f"[{vh.metric_ci_lo},{vh.metric_ci_hi}]" \
               if vh.metric_ci_lo is not None else "   N/A"
        print(f"  {'Vol'::<10} {vh.metric_value or 0:>8.4f}  {ci_v:>18}  "
              f"{'PASS' if vh.passed else 'FAIL':>6}")
        print(f"           Benchmark rank-corr: {vh.benchmark_metric}")

        # Dir head
        ci_d = f"[{dh.metric_ci_lo},{dh.metric_ci_hi}]" \
               if dh.metric_ci_lo is not None else "   N/A"
        acc_ci = f"[{dh.accuracy_ci_lo},{dh.accuracy_ci_hi}]" \
                 if dh.accuracy_ci_lo is not None else "N/A"
        print(f"  {'Dir IC'::<10} {dh.metric_value or 0:>8.4f}  {ci_d:>18}  "
              f"{'PASS' if dh.passed else 'FAIL':>6}")
        print(f"           Accuracy: {dh.accuracy:.4f}  CI={acc_ci}  "
              f"Majority baseline: {dh.majority_baseline:.4f}  Brier: {dh.brier_score:.4f}")

    print("\n" + "=" * 78)
    print("  POLICY ENABLE STATUS (pre-registered gate):")
    for symbol, res in all_results.items():
        v = "ENABLED" if res["vol_head"].passed  else "DISABLED (head failed)"
        d = "ENABLED" if res["dir_head"].passed  else "DISABLED (head failed)"
        print(f"  {symbol}: Policy V = {v} | Policy D = {d}")
    print("=" * 78)
    print("\n  Phase 2 COMPLETE. Report results and wait for confirmation")
    print("  before building Phase 3 (self-improving loop).")


def main() -> None:
    from selfimprove.data        import BarLoader
    from selfimprove.split       import compute_split, make_wf_blocks
    from selfimprove.benchmarks  import majority_side_accuracy
    from selfimprove.walkforward import run_walkforward
    from selfimprove.registry    import ExperimentRegistry

    t0      = time.perf_counter()
    symbols = ["SPY", "QQQ"]

    # Build split
    bars_by_sym = {s: BarLoader(s).load_all_unsafe().index for s in symbols}
    split = compute_split(bars_by_sym)

    registry = ExperimentRegistry()
    all_results = {}

    for symbol in symbols:
        out_path = Path(ROOT) / "selfimprove" / "output" / f"{symbol}_phase2.json"
        if out_path.exists():
            log.info("%s: phase2 already done -- loading cached", symbol)
            with open(out_path) as fh:
                raw = json.load(fh)
            # Reconstruct dataclasses from dict
            from selfimprove.walkforward import HeadResult
            raw["vol_head"] = HeadResult(**raw["vol_head"])
            raw["dir_head"] = HeadResult(**raw["dir_head"])
            all_results[symbol] = raw
            continue

        t1        = time.perf_counter()
        base_feat = load_base_features(symbol, split)
        blocks    = make_wf_blocks(split, base_feat.index)
        maj_base  = majority_side_accuracy(base_feat)

        log.info("%s: %d WF blocks, %d base features rows", symbol, len(blocks), len(base_feat))

        res = run_walkforward(symbol, base_feat, blocks, majority_baseline=maj_base)
        all_results[symbol] = res

        # Serialize and save
        serialized = {
            "symbol":     symbol,
            "n_blocks":   res["n_blocks"],
            "vol_blocks": res["vol_blocks"],
            "dir_blocks": res["dir_blocks"],
            "vol_head":   _to_json(res["vol_head"]),
            "dir_head":   _to_json(res["dir_head"]),
        }
        with open(out_path, "w") as fh:
            json.dump(serialized, fh, indent=2)

        # Log to experiment registry
        vh = res["vol_head"]
        dh = res["dir_head"]
        registry.log_experiment(
            phase=2, symbol=symbol,
            config={"learner_grid": "all_6", "wf_blocks": len(blocks)},
            windows={"train_start": str(split.data_start.date()),
                     "test_end": str(split.holdout_cutoff.date())},
            metrics={
                "vol_rank_corr":     vh.metric_value,
                "vol_rank_corr_ci_lo": vh.metric_ci_lo,
                "vol_rank_corr_ci_hi": vh.metric_ci_hi,
                "dir_ic_spearman":   dh.metric_value,
                "dir_ic_ci_lo":      dh.metric_ci_lo,
                "dir_ic_ci_hi":      dh.metric_ci_hi,
                "dir_accuracy":      dh.accuracy,
                "dir_accuracy_ci_lo": dh.accuracy_ci_lo,
                "dir_accuracy_ci_hi": dh.accuracy_ci_hi,
                "dir_calibration_err": dh.brier_score,
            },
            decision="promoted" if (vh.passed and dh.passed) else
                     ("partial" if (vh.passed or dh.passed) else "rejected"),
        )

        log.info("%s done in %.1fs", symbol, time.perf_counter() - t1)

    print_phase2_table(all_results)
    print(f"\n  Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

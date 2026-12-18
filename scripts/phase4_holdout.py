"""
scripts/phase4_holdout.py — Single holdout run. ONE EXECUTION, NO TUNING AFTER.
"""
from __future__ import annotations
import json, logging, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("phase4")

import numpy as np


def bar_stats(r, ppy):
    r = np.array(r, dtype=float); r = r[np.isfinite(r)]; n = len(r)
    if n < 2 or r.std() == 0: return {}
    sr  = float(r.mean() / r.std() * np.sqrt(ppy))
    cum = np.cumsum(r); pk = np.maximum.accumulate(cum)
    dd  = float((np.exp(pk) - np.exp(cum)).max())
    cag = float(np.exp(r.sum()) ** (ppy / n) - 1)
    rng = np.random.default_rng(42)
    bs  = 26; nb = max(1, n // bs)
    boots = np.array([
        (lambda s: s.mean()/s.std()*np.sqrt(ppy) if s.std() > 0 else 0)(
            np.concatenate([r[st:st+bs] for st in rng.integers(0,max(n-bs,1),nb)])[:n])
        for _ in range(1000)])
    return {"n":n,"sharpe":round(sr,4),"sharpe_ci_lo":round(float(np.percentile(boots,2.5)),4),
            "sharpe_ci_hi":round(float(np.percentile(boots,97.5)),4),
            "max_dd":round(dd,5),"cagr":round(cag,4)}


def policy_v_returns(feat, symbol, model, feat_cols, scaler):
    """Run Policy V bar-by-bar on feat, return list of bar log-returns."""
    from selfimprove.config import (VOL_TARGET_ANNUAL, MAX_LEVERAGE_CAP,
                                    COST_BPS_PER_SIDE, DD_KILL_PCT, PERIODS_PER_YEAR)
    import pandas as pd
    close  = feat["close"].values
    n      = len(feat)
    cost   = COST_BPS_PER_SIDE.get(symbol, 1.5) * 1e-4
    et     = feat.index.tz_convert("US/Eastern")
    dates  = np.array(et.date)
    day1   = np.concatenate([[True], dates[1:] != dates[:-1]])

    ret_list, peak, killed = [], 0.0, False
    for i in range(n):
        row   = feat.iloc[i:i+1][feat_cols].values
        Xs    = np.nan_to_num(scaler.transform(row), nan=0.0, posinf=0.0, neginf=0.0)
        pv    = max(float(model.predict(Xs)[0]) * np.sqrt(PERIODS_PER_YEAR), 1e-4)
        exp   = min(VOL_TARGET_ANNUAL / pv, MAX_LEVERAGE_CAP) if not killed else 0.0
        bar_r = exp * (np.log(close[i]/close[i-1]) if i > 0 and close[i-1] > 0 else 0.0)
        rebal = cost if day1[i] and not killed else 0.0
        net   = bar_r - rebal
        ret_list.append(net)
        cum = sum(ret_list); peak = max(peak, cum)
        if not killed and (np.exp(peak) - np.exp(cum)) > DD_KILL_PCT:
            killed = True
        if killed and day1[i] and i > 0:
            killed = False; peak = sum(ret_list)
    return ret_list


def main():
    from selfimprove.data            import BarLoader
    from selfimprove.split           import compute_split, make_wf_blocks
    from selfimprove.features        import build_base_cache, add_hmm_features, get_feature_cols
    from selfimprove.benchmarks      import benchmark_buy_and_hold, benchmark_trailing_vol
    from selfimprove.selfimprove_loop import _train_vol_model, purge_overlap
    from selfimprove.config          import PERIODS_PER_YEAR, H_BARS, EMBARGO
    from selfimprove.registry        import ExperimentRegistry

    out = ROOT / "selfimprove" / "output" / "phase4_holdout.json"
    if out.exists():
        log.info("Holdout already run -- refusing to re-run. Results: %s", out)
        with open(out) as f: data = json.load(f)
        _print(data); return

    t0      = time.perf_counter()
    symbols = ["SPY", "QQQ"]
    bars_by = {s: BarLoader(s).load_all_unsafe().index for s in symbols}
    split   = compute_split(bars_by)
    reg     = ExperimentRegistry()
    results = {}

    for symbol in symbols:
        log.info("=== %s holdout ===", symbol)
        loader    = BarLoader(symbol)
        dev       = loader.load_dev(split.holdout_cutoff)
        holdout   = loader.load_holdout(split.holdout_cutoff, allow_holdout=True, caller="phase4")
        base_feat = build_base_cache(symbol, dev, force_recompute=False)
        blocks    = make_wf_blocks(split, base_feat.index)

        # --- Train final incumbent on full dev (purged from holdout start) ---
        raw_idx = base_feat.index
        purged  = purge_overlap(raw_idx, split.holdout_cutoff, h_bars=H_BARS, embargo=EMBARGO)
        tm      = __import__("pandas").Series(False, index=base_feat.index)
        tm.loc[purged] = True
        feat_hmm = add_hmm_features(base_feat, tm)
        m = _train_vol_model(feat_hmm, purged, f"{symbol}_final", trained_at=split.holdout_cutoff)
        if m is None:
            log.error("%s: final model training failed", symbol); continue

        feat_cols = get_feature_cols(feat_hmm)

        # --- Holdout base features ---
        import pandas as pd
        base_ho = build_base_cache.__module__  # just import path, not needed
        # Compute holdout base features (no HMM re-fit — use dev-trained HMM params)
        from selfimprove.features import compute_base_features, make_labels
        ho_base = compute_base_features(holdout)
        ho_base = make_labels(ho_base)
        # Add HMM with dev train mask extended to holdout
        full_df = pd.concat([base_feat, ho_base])
        full_df = full_df[~full_df.index.duplicated()]
        tm2     = pd.Series(False, index=full_df.index)
        tm2.loc[purged] = True
        full_hmm = add_hmm_features(full_df, tm2)
        ho_feat  = full_hmm.loc[ho_base.index]

        # --- Policy V on holdout ---
        pv_ret = policy_v_returns(ho_feat, symbol, m.model, feat_cols, m.scaler)

        # --- B&H and TVM benchmarks on holdout ---
        bh  = benchmark_buy_and_hold(ho_feat)
        tvm = benchmark_trailing_vol(ho_feat, symbol)

        pv_st = bar_stats(pv_ret, PERIODS_PER_YEAR)
        results[symbol] = {
            "policy_v":       pv_st,
            "buy_and_hold":   bh["stats"],
            "tvm_static":     tvm["stats"],
            "n_holdout_bars": len(ho_feat),
        }
        reg.log_experiment(phase=4, symbol=symbol, config={},
            windows={"holdout_start": str(split.holdout_cutoff.date())},
            metrics=pv_st, decision="holdout_run")
        log.info("%s: Sharpe=%.4f CI=[%.4f,%.4f] MaxDD=%.4f CAGR=%.4f",
                 symbol, pv_st.get("sharpe",0) or 0,
                 pv_st.get("sharpe_ci_lo",0) or 0, pv_st.get("sharpe_ci_hi",0) or 0,
                 pv_st.get("max_dd",0) or 0, pv_st.get("cagr",0) or 0)

    results["elapsed"] = round(time.perf_counter() - t0, 1)
    with open(out, "w") as f: json.dump(results, f, indent=2)
    log.info("Holdout results written -> %s", out)
    _print(results)


def _print(res):
    ppy = 252*26
    print("\n" + "="*72)
    print("  PHASE 4 -- FINAL HOLDOUT RESULTS  (single run, no tuning after)")
    print("="*72)
    print(f"  {'Symbol':<6}  {'Policy':<22}  {'Sharpe':>7}  {'CI 95%':>16}  {'MaxDD':>7}  {'CAGR':>7}")
    print("  " + "-"*68)
    for sym in ["SPY","QQQ"]:
        r = res.get(sym, {}); nbars = r.get("n_holdout_bars","?")
        for label, st in [
            ("Policy V (self-impr.)", r.get("policy_v",{})),
            ("Buy & Hold",            r.get("buy_and_hold",{})),
            ("TVM static",            r.get("tvm_static",{})),
        ]:
            sh = st.get("sharpe") or 0
            lo = st.get("sharpe_ci_lo"); hi = st.get("sharpe_ci_hi")
            ci = f"[{lo:.3f},{hi:.3f}]" if lo is not None and hi is not None else "       N/A"
            print(f"  {sym:<6}  {label:<22}  {sh:>7.3f}  {ci:>16}  "
                  f"{st.get('max_dd') or 0:>7.4f}  {st.get('cagr') or 0:>7.3f}")
        print(f"         n_holdout_bars={nbars}")
    print("="*72)
    print("  Direction policy: DISABLED (failed Phase 2 gate)")
    print("  Holdout cutoff: 2025-12-01  (LOCKED, opened once)")


if __name__ == "__main__":
    main()

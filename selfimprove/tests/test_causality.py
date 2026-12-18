"""
Phase 0 Test 1: Causality

Verify that features and predictions at bar t are bit-identical whether
we pass df.iloc[:t+1] or a perturbed version of df where all bars after t
are replaced with noise.

Pass condition: max absolute feature difference across all causal features = 0.
"""
import numpy as np
import pandas as pd
import pytest

from selfimprove.features import compute_base_features


def _make_synthetic_bars(n: int, seed: int = 0) -> pd.DataFrame:
    """Generate synthetic 15-min OHLCV bars."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-02 14:30", periods=n, freq="15min", tz="UTC")
    close = 500 + np.cumsum(rng.normal(0, 0.5, n))
    high  = close + rng.uniform(0.1, 1.0, n)
    low   = close - rng.uniform(0.1, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    vol   = rng.integers(1000, 50000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_causality_features_bit_identical():
    """
    At every bar t, features computed on df[:t+1] must equal those
    computed on the FULL df (which has future bars).
    Equivalently, perturbing bars after t must not change features at t.
    """
    n   = 200
    df  = _make_synthetic_bars(n, seed=42)
    t   = 100   # test bar

    # Compute features on the full DataFrame
    full_feat = compute_base_features(df)

    # Perturb ALL bars after t with extreme random noise
    df_perturbed = df.copy()
    rng = np.random.default_rng(999)
    df_perturbed.iloc[t + 1:] = df_perturbed.iloc[t + 1:] * rng.uniform(0.5, 2.0, (n - t - 1, 5))

    perturbed_feat = compute_base_features(df_perturbed)

    # All feature values at row t must be bit-identical
    causal_cols = [c for c in full_feat.columns
                   if c not in ("open", "high", "low", "close", "volume")]

    max_diff = 0.0
    for col in causal_cols:
        v1 = full_feat[col].iloc[t]
        v2 = perturbed_feat[col].iloc[t]
        if pd.isna(v1) and pd.isna(v2):
            continue
        if pd.isna(v1) or pd.isna(v2):
            max_diff = np.inf
            break
        max_diff = max(max_diff, abs(float(v1) - float(v2)))

    assert max_diff == 0.0, (
        f"Causality violated: max feature difference at bar t={t} is {max_diff:.2e}. "
        "Future bars are leaking into features."
    )


def test_causality_truncated_vs_full():
    """
    Features computed on df.iloc[:t+1] alone must match
    features computed on the full df at row t.
    """
    n  = 150
    df = _make_synthetic_bars(n, seed=7)
    t  = 80

    full_feat   = compute_base_features(df)
    trunc_feat  = compute_base_features(df.iloc[:t + 1])

    causal_cols = [c for c in full_feat.columns
                   if c not in ("open", "high", "low", "close", "volume")]

    for col in causal_cols:
        v_full  = full_feat[col].iloc[t]
        v_trunc = trunc_feat[col].iloc[t]
        if pd.isna(v_full) and pd.isna(v_trunc):
            continue
        assert not pd.isna(v_full) and not pd.isna(v_trunc), (
            f"NaN mismatch in column '{col}' at bar {t}"
        )
        assert abs(float(v_full) - float(v_trunc)) == 0.0, (
            f"Column '{col}' differs between full and truncated at bar {t}: "
            f"full={v_full}, trunc={v_trunc}"
        )

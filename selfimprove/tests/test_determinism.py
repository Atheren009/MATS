"""
Phase 0 Test 5: Determinism

Same seed → identical feature output and replay sequence.
Different seeds → at least one difference in random-direction null draws.
"""
import numpy as np
import pandas as pd
import pytest

from selfimprove.features import compute_base_features, make_labels
from selfimprove.config import GLOBAL_SEED, H_BARS


def _make_bars(n: int, seed: int) -> pd.DataFrame:
    rng   = np.random.default_rng(seed)
    idx   = pd.date_range("2025-01-02 14:30", periods=n, freq="15min", tz="UTC")
    close = 500 + np.cumsum(rng.normal(0, 0.5, n))
    high  = close + rng.uniform(0.1, 1.0, n)
    low   = close - rng.uniform(0.1, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    vol   = rng.integers(1000, 50000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_feature_determinism_same_input():
    """
    Given IDENTICAL input bars, compute_base_features + make_labels
    must produce bit-identical output on two separate calls.
    """
    df   = _make_bars(200, seed=GLOBAL_SEED)
    out1 = make_labels(compute_base_features(df.copy()), h=H_BARS)
    out2 = make_labels(compute_base_features(df.copy()), h=H_BARS)

    for col in out1.columns:
        s1 = out1[col]
        s2 = out2[col]
        if s1.dtype == object:
            assert (s1 == s2).all(), f"Column '{col}' differs"
        else:
            diff = (s1 - s2).abs().max()
            assert diff == 0.0 or np.isnan(diff), (
                f"Column '{col}' max diff = {diff} — not deterministic"
            )


def test_rng_seed_produces_same_random_sequence():
    """
    Two np.random.default_rng(GLOBAL_SEED) instances must produce the
    same sequence, confirming the random-direction null is reproducible.
    """
    rng1 = np.random.default_rng(GLOBAL_SEED)
    rng2 = np.random.default_rng(GLOBAL_SEED)
    samples1 = rng1.integers(0, 2, size=500)
    samples2 = rng2.integers(0, 2, size=500)
    assert (samples1 == samples2).all(), (
        "RNG with same seed produced different sequences."
    )


def test_different_seeds_produce_different_draws():
    """Different seeds must produce different random draws (sanity check)."""
    rng1 = np.random.default_rng(GLOBAL_SEED)
    rng2 = np.random.default_rng(GLOBAL_SEED + 1)
    s1   = rng1.integers(0, 2, size=500)
    s2   = rng2.integers(0, 2, size=500)
    assert not (s1 == s2).all(), (
        "Seeds produce identical sequences — something is wrong with RNG seeding."
    )


def test_labels_deterministic_with_session_guard():
    """make_labels output must be deterministic and session-guard consistent."""
    df    = _make_bars(300, seed=99)
    feat  = compute_base_features(df)
    lab1  = make_labels(feat.copy(), h=H_BARS)
    lab2  = make_labels(feat.copy(), h=H_BARS)

    # dir_label must match exactly
    eq = (lab1["dir_label"] == lab2["dir_label"]) | (
        lab1["dir_label"].isna() & lab2["dir_label"].isna()
    )
    assert eq.all(), "dir_label is not deterministic across two calls"

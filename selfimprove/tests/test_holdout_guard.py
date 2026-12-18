"""
Phase 0 Test 3: Holdout Guard

Verify that:
1. load_holdout() with allow_holdout=False raises HoldoutAccessError.
2. load_holdout() with allow_holdout=True returns only bars >= cutoff.
3. load_dev()   returns only bars < cutoff.
4. Every access attempt (allowed or denied) is logged to the registry DB.
"""
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from selfimprove.data import BarLoader, HoldoutAccessError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_csv(tmp_path: Path) -> Path:
    """Write a minimal 1-min CSV for SPY covering 2025-01-02 regular session."""
    n   = 400   # 400 1-min bars ≈ 6.5 h of data
    idx = pd.date_range("2025-01-02 14:30", periods=n, freq="1min", tz="UTC")
    rng = np.random.default_rng(42)
    close = 500 + np.cumsum(rng.normal(0, 0.1, n))
    df = pd.DataFrame({
        "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S%z"),
        "symbol":    "SPY",
        "open":      close + rng.normal(0, 0.05, n),
        "high":      close + rng.uniform(0, 0.5, n),
        "low":       close - rng.uniform(0, 0.5, n),
        "close":     close,
        "volume":    rng.integers(1000, 10000, n).astype(float),
    })
    p = tmp_path / "SPY_test.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture()
def tmp_registry(tmp_path: Path, monkeypatch):
    """Point REGISTRY_DB to a temp file for isolation."""
    db = tmp_path / "test_registry.db"
    import selfimprove.data as data_mod
    monkeypatch.setattr(data_mod, "REGISTRY_DB", db)
    return db


@pytest.fixture()
def loader(tmp_csv: Path) -> BarLoader:
    return BarLoader("SPY", csv_path=tmp_csv)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_holdout_raises_without_flag(loader: BarLoader, tmp_registry: Path):
    """load_holdout(allow_holdout=False) must raise HoldoutAccessError."""
    resampled = loader._load_resampled()
    cutoff    = resampled.index[len(resampled) // 2]

    with pytest.raises(HoldoutAccessError):
        loader.load_holdout(cutoff, allow_holdout=False, caller="test")


def test_holdout_access_logged(loader: BarLoader, tmp_registry: Path):
    """Every holdout access attempt must be logged — both allowed and denied."""
    resampled = loader._load_resampled()
    cutoff    = resampled.index[len(resampled) // 2]

    # Denied access
    with pytest.raises(HoldoutAccessError):
        loader.load_holdout(cutoff, allow_holdout=False, caller="test_denied")

    # Allowed access
    loader.load_holdout(cutoff, allow_holdout=True, caller="test_allowed")

    with sqlite3.connect(tmp_registry) as conn:
        rows = conn.execute("SELECT * FROM holdout_access_log").fetchall()

    assert len(rows) == 2, f"Expected 2 log entries, got {len(rows)}"
    # Row 0: denied (allow_flag=0), Row 1: allowed (allow_flag=1)
    assert rows[0][3] == 0, "Denied access should have allow_flag=0"
    assert rows[1][3] == 1, "Allowed access should have allow_flag=1"


def test_dev_bars_before_cutoff(loader: BarLoader, tmp_registry: Path):
    """load_dev() must return ONLY bars strictly before the cutoff."""
    resampled = loader._load_resampled()
    cutoff    = resampled.index[len(resampled) // 2]

    dev = loader.load_dev(cutoff)
    assert (dev.index < cutoff).all(), (
        "dev bars contain bars at or after holdout cutoff"
    )
    assert len(dev) > 0, "dev set is empty"


def test_holdout_bars_from_cutoff(loader: BarLoader, tmp_registry: Path):
    """load_holdout(allow_holdout=True) must return ONLY bars >= cutoff."""
    resampled = loader._load_resampled()
    cutoff    = resampled.index[len(resampled) // 2]

    holdout = loader.load_holdout(cutoff, allow_holdout=True, caller="test_check")
    if len(holdout) == 0:
        pytest.skip("Holdout slice empty after session filter (tiny fixture)")
    assert (holdout.index >= cutoff).all(), (
        "holdout bars contain bars before the cutoff"
    )


def test_dev_plus_holdout_covers_all(loader: BarLoader, tmp_registry: Path):
    """dev + holdout should together cover all bars (no gaps, no overlaps)."""
    resampled = loader._load_resampled()
    n         = len(resampled)
    cutoff    = resampled.index[n // 2]

    dev     = loader.load_dev(cutoff)
    holdout = loader.load_holdout(cutoff, allow_holdout=True, caller="test_cover")

    combined = pd.concat([dev, holdout]).sort_index()
    assert len(combined) == n, (
        f"dev({len(dev)}) + holdout({len(holdout)}) = {len(combined)} ≠ {n}"
    )
    assert combined.index.is_monotonic_increasing
    overlap = dev.index.intersection(holdout.index)
    assert len(overlap) == 0, f"Dev and holdout overlap on {len(overlap)} bars"

"""
Phase 0 Test 2: Purge

Verify that NO training label window overlaps any validation or test
window after purge_overlap() is applied.

A label window for bar at index i spans [i, i + H_BARS).
The test checks that for every training bar t, t + H_BARS < eval_start.
"""
import numpy as np
import pandas as pd
import pytest

from selfimprove.config import H_BARS, EMBARGO
from selfimprove.split import purge_overlap


def _make_index(start: str, n: int, freq: str = "15min") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq=freq, tz="UTC")


def test_purge_no_overlap():
    """
    After purge, no training bar's label window [t, t+H_BARS) should
    extend into or past eval_start.
    """
    n           = 500
    idx         = _make_index("2025-01-02 14:30", n)
    eval_start  = idx[300]   # evaluation starts at bar 300

    purged_idx  = purge_overlap(idx, eval_start, h_bars=H_BARS, embargo=EMBARGO)

    if len(purged_idx) == 0:
        pytest.skip("Purged index is empty — embargo larger than train window (expected for tiny n)")

    # Last training bar position in original index
    last_train_pos = idx.get_loc(purged_idx[-1])

    # The label window of the last training bar: [last_train_pos, last_train_pos + H_BARS)
    # This must be strictly before eval_start position
    eval_pos = idx.get_loc(eval_start)

    assert last_train_pos + H_BARS < eval_pos, (
        f"Purge failed: last training bar at pos={last_train_pos}, "
        f"label reaches pos={last_train_pos + H_BARS}, "
        f"but eval_start is at pos={eval_pos}. "
        "Label window overlaps eval window."
    )


def test_purge_embargo_respected():
    """
    The embargo gap (H_BARS additional bars beyond the label window)
    must also be respected.
    """
    n          = 300
    idx        = _make_index("2025-03-01 14:30", n)
    eval_start = idx[200]

    purged_idx = purge_overlap(idx, eval_start, h_bars=H_BARS, embargo=EMBARGO)
    if len(purged_idx) == 0:
        return  # trivially OK if all training bars are purged

    eval_pos       = idx.get_loc(eval_start)
    last_train_pos = idx.get_loc(purged_idx[-1])

    # gap = eval_pos - last_train_pos - 1   (number of bars between last train and eval)
    gap = eval_pos - last_train_pos - 1
    required_gap = H_BARS + EMBARGO - 1   # label window + embargo

    assert gap >= required_gap, (
        f"Embargo not respected: gap={gap} bars, required={required_gap}."
    )


def test_purge_all_bars_before_short_window():
    """
    If eval_start is too early, purge should return an empty index
    rather than crash.
    """
    n          = 20
    idx        = _make_index("2025-01-02 14:30", n)
    eval_start = idx[2]   # eval starts almost immediately

    purged_idx = purge_overlap(idx, eval_start, h_bars=H_BARS, embargo=EMBARGO)
    assert len(purged_idx) == 0, (
        f"Expected empty purged index, got {len(purged_idx)} bars."
    )

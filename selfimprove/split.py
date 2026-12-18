"""
selfimprove/split.py — Train/dev/holdout date split.

The holdout is the last HOLDOUT_MONTHS of the COMMON date range across
all Phase-1 symbols.  The cutoff date is computed once, printed, and
stored.  Dev code cannot read holdout bars (enforced in data.py).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timezone
from typing import Sequence

import pandas as pd
from dateutil.relativedelta import relativedelta

from .config import (
    HOLDOUT_MONTHS,
    MIN_TRAIN_MONTHS,
    WF_TEST_BLOCK_MONTHS,
    WF_INNER_VAL_MONTHS,
    EMBARGO,
    H_BARS,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DateSplit:
    """All key dates for one run."""
    data_start:     pd.Timestamp   # first bar across all symbols
    data_end:       pd.Timestamp   # last bar across all symbols
    holdout_cutoff: pd.Timestamp   # first holdout bar (inclusive)
    dev_end:        pd.Timestamp   # last dev bar (exclusive of holdout)


@dataclass(frozen=True)
class WFBlock:
    """One expanding walk-forward block."""
    train_start: pd.Timestamp
    train_end:   pd.Timestamp   # exclusive — purge drops [train_end - H_BARS, ...]
    val_start:   pd.Timestamp   # inner validation start (last 2 months of train window)
    val_end:     pd.Timestamp   # exclusive
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp   # exclusive


def compute_split(bars_per_symbol: dict[str, pd.DatetimeIndex]) -> DateSplit:
    """
    Compute the locked split from the common date range.

    Parameters
    ----------
    bars_per_symbol : dict symbol → DatetimeIndex of the symbol's 15-min bars

    Returns
    -------
    DateSplit with all key dates.  Prints the holdout cutoff.
    """
    starts = [idx.min() for idx in bars_per_symbol.values()]
    ends   = [idx.max() for idx in bars_per_symbol.values()]

    # Common range = latest start, earliest end
    common_start = max(starts)
    common_end   = min(ends)

    # Holdout = last HOLDOUT_MONTHS of common range
    # Convert to tz-naive UTC before Period arithmetic to avoid the
    # "will drop timezone info" UserWarning.
    common_end_naive = common_end.tz_convert("UTC").tz_localize(None)
    holdout_cutoff_naive = (
        common_end_naive.to_period("M") - HOLDOUT_MONTHS + 1
    ).to_timestamp(how="S")
    holdout_cutoff = holdout_cutoff_naive.tz_localize("UTC")

    # Snap to first actual bar at or after computed cutoff
    all_bars = sorted(set().union(*[idx.tolist() for idx in bars_per_symbol.values()]))
    all_bars = pd.DatetimeIndex(all_bars)
    candidates = all_bars[all_bars >= holdout_cutoff]
    if len(candidates) == 0:
        raise ValueError("No bars found at or after holdout cutoff.")
    holdout_cutoff = candidates[0]

    split = DateSplit(
        data_start     = common_start,
        data_end       = common_end,
        holdout_cutoff = holdout_cutoff,
        dev_end        = holdout_cutoff,
    )

    print(
        f"\n{'='*60}\n"
        f"  DATA SPLIT (LOCKED)\n"
        f"  Common start : {split.data_start.date()}\n"
        f"  Common end   : {split.data_end.date()}\n"
        f"  Holdout from : {split.holdout_cutoff.date()}  "
        f"({HOLDOUT_MONTHS} months)\n"
        f"  Dev ends     : {split.dev_end.date()}\n"
        f"{'='*60}\n"
    )
    log.info("Holdout cutoff: %s", split.holdout_cutoff.date())
    return split


def make_wf_blocks(split: DateSplit, bars: pd.DatetimeIndex) -> list[WFBlock]:
    """
    Build expanding walk-forward blocks over the dev period.

    - Minimum training window: MIN_TRAIN_MONTHS before first test block.
    - Test blocks: WF_TEST_BLOCK_MONTHS each (calendar month boundaries).
    - Inner validation: last WF_INNER_VAL_MONTHS of each training window.
    - Purge/embargo between train end and validation/test start: H_BARS + EMBARGO.
    """
    dev_bars   = bars[bars < split.holdout_cutoff]
    if len(dev_bars) == 0:
        raise ValueError("No dev bars available.")
    dev_start  = dev_bars.min()
    dev_end    = split.holdout_cutoff

    dev_start_naive = dev_start.tz_convert("UTC").tz_localize(None)

    # First test block starts at dev_start + MIN_TRAIN_MONTHS
    first_test_start = (
        dev_start_naive.to_period("M") + MIN_TRAIN_MONTHS
    ).to_timestamp(how="S").tz_localize("UTC")

    blocks: list[WFBlock] = []
    test_start = first_test_start

    while True:
        ts_naive = test_start.tz_convert("UTC").tz_localize(None)
        test_end = (
            ts_naive.to_period("M") + WF_TEST_BLOCK_MONTHS
        ).to_timestamp(how="S").tz_localize("UTC")

        if test_end > dev_end:
            break

        # Inner validation: last WF_INNER_VAL_MONTHS of training window
        val_start = (
            ts_naive.to_period("M") - WF_INNER_VAL_MONTHS
        ).to_timestamp(how="S").tz_localize("UTC")

        blocks.append(WFBlock(
            train_start = dev_start,
            train_end   = val_start,   # purge gap applied in feature code
            val_start   = val_start,
            val_end     = test_start,
            test_start  = test_start,
            test_end    = test_end,
        ))
        test_start = test_end

    log.info("Walk-forward blocks: %d", len(blocks))
    for i, b in enumerate(blocks):
        log.debug(
            "  Block %02d: train %s–%s | val %s–%s | test %s–%s",
            i, b.train_start.date(), b.train_end.date(),
            b.val_start.date(), b.val_end.date(),
            b.test_start.date(), b.test_end.date(),
        )
    return blocks


def purge_overlap(
    train_index: pd.DatetimeIndex,
    eval_start:  pd.Timestamp,
    h_bars:      int = H_BARS,
    embargo:     int = EMBARGO,
) -> pd.DatetimeIndex:
    """
    Drop training samples whose label window [t, t+h_bars) overlaps
    eval_start, plus an embargo of `embargo` bars.

    Returns a filtered DatetimeIndex suitable for iloc selection.
    """
    # Latest allowed train bar: eval_start minus h_bars + embargo positions
    # We work in bar-count space — find position of eval_start in the index
    positions = train_index.searchsorted(eval_start)
    cutoff_pos = positions - h_bars - embargo
    if cutoff_pos <= 0:
        return train_index[:0]   # empty
    return train_index[:cutoff_pos]

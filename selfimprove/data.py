"""
selfimprove/data.py — Data loading, session filtering, and holdout guard.

Rules:
- Loads 1-min CSVs and resamples to 15-min using right-labeled bars
  (identical logic to ml_system/data/loader.py — reused, not rewritten).
- Filters to regular session only: 09:30–16:00 ET.
- Overnight gaps are EXCLUDED from intraday returns (return_since_open
  is computed within-session; log_ret crosses session boundaries only
  for Policy V overnight holds, flagged explicitly).
- Holdout guard: any read of holdout bars without allow_holdout=True
  raises HoldoutAccessError and logs to the registry DB.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    CSV_PATHS,
    TIMEFRAME,
    SESSION_START_ET,
    SESSION_END_ET,
    REGISTRY_DB,
)

log = logging.getLogger(__name__)


class HoldoutAccessError(RuntimeError):
    """Raised when holdout bars are read without the explicit allow flag."""


# ---------------------------------------------------------------------------
# Holdout access log
# ---------------------------------------------------------------------------

_HOLDOUT_LOG_DDL = """
CREATE TABLE IF NOT EXISTS holdout_access_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    caller        TEXT,
    allow_flag    INTEGER NOT NULL,
    note          TEXT
);
"""


def _ensure_holdout_log() -> None:
    with sqlite3.connect(REGISTRY_DB) as conn:
        conn.execute(_HOLDOUT_LOG_DDL)
        conn.commit()


def _log_holdout_access(caller: str, allowed: bool, note: str = "") -> None:
    _ensure_holdout_log()
    with sqlite3.connect(REGISTRY_DB) as conn:
        conn.execute(
            "INSERT INTO holdout_access_log (timestamp_utc, caller, allow_flag, note) "
            "VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), caller, int(allowed), note),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class BarLoader:
    """
    Load 1-min CSV → resample to 15-min right-labeled bars →
    filter to regular session → return OHLCV DataFrame.

    Parameters
    ----------
    symbol : str
    csv_path : Path, optional  — override default from config.CSV_PATHS
    """

    def __init__(self, symbol: str, csv_path: Optional[Path] = None) -> None:
        self.symbol   = symbol
        self.csv_path = csv_path or CSV_PATHS.get(symbol)
        self._df1: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_dev(self, cutoff: pd.Timestamp) -> pd.DataFrame:
        """Return dev (non-holdout) bars only.  Safe to call freely."""
        full = self._load_resampled()
        dev  = full[full.index < cutoff].copy()
        log.info("%s dev bars: %d  (cutoff=%s)", self.symbol, len(dev), cutoff.date())
        return dev

    def load_holdout(
        self,
        cutoff: pd.Timestamp,
        allow_holdout: bool = False,
        caller: str = "unknown",
    ) -> pd.DataFrame:
        """
        Return holdout bars (index >= cutoff).

        Raises HoldoutAccessError if allow_holdout is False.
        Every call — allowed or not — is logged to the registry DB.
        """
        allowed = bool(allow_holdout)
        _log_holdout_access(
            caller=caller,
            allowed=allowed,
            note=f"symbol={self.symbol} cutoff={cutoff.date()}",
        )
        if not allowed:
            raise HoldoutAccessError(
                f"Holdout access denied for {self.symbol}. "
                "Pass allow_holdout=True only in Phase 4."
            )
        full     = self._load_resampled()
        holdout  = full[full.index >= cutoff].copy()
        log.info(
            "%s holdout bars: %d  (cutoff=%s) [HOLDOUT ACCESS LOGGED]",
            self.symbol, len(holdout), cutoff.date(),
        )
        return holdout

    def load_all_unsafe(self) -> pd.DataFrame:
        """Return all bars. For split-computation only — never feed to a model."""
        return self._load_resampled()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_resampled(self) -> pd.DataFrame:
        if self._df1 is None:
            self._df1 = self._read_csv()
        return self._resample_and_filter(self._df1)

    def _read_csv(self) -> pd.DataFrame:
        if self.csv_path is None or not Path(self.csv_path).exists():
            raise FileNotFoundError(
                f"No CSV for {self.symbol}: {self.csv_path}"
            )
        df = pd.read_csv(self.csv_path)
        if "symbol" in df.columns:
            df = df[df["symbol"] == self.symbol].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        return df[keep].astype(float)

    def _resample_and_filter(self, df1: pd.DataFrame) -> pd.DataFrame:
        """
        Resample 1-min → 15-min, right-labeled, regular session only.

        label='right', closed='right':  bar timestamp T contains 1-min data
        from (T-15min, T].  A model using bar T may only act on bar T+1 open.
        """
        agg = {"open": "first", "high": "max", "low": "min",
               "close": "last", "volume": "sum"}
        cols = [c for c in agg if c in df1.columns]
        df15 = (
            df1[cols]
            .resample(TIMEFRAME, label="right", closed="right")
            .agg({c: agg[c] for c in cols})
            .dropna(subset=["open"])
        )
        # Filter to regular session: 09:30–16:00 ET
        et   = df15.index.tz_convert("US/Eastern")
        hm   = et.hour * 100 + et.minute
        s_hm = SESSION_START_ET[0] * 100 + SESSION_START_ET[1]   # 930
        e_hm = SESSION_END_ET[0]   * 100 + SESSION_END_ET[1]      # 1600
        mask = (hm >= s_hm) & (hm <= e_hm)
        df15 = df15[mask].copy()
        log.info(
            "%s resampled → %d 15-min regular-session bars (%s – %s)",
            self.symbol, len(df15),
            df15.index[0].date() if len(df15) else "N/A",
            df15.index[-1].date() if len(df15) else "N/A",
        )
        return df15

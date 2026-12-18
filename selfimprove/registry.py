"""
selfimprove/registry.py — Experiment registry (SQLite).

One row per experiment/trial.  Columns match the Phase 3 spec:
    experiment_id, global_trial_count, config_hash, train/val window,
    feature_set_hash, validation metrics, shadow metrics, DSR, SPA p-value,
    decision, reason.

Every holdout access is logged to a separate table (see data.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import REGISTRY_DB

log = logging.getLogger(__name__)

_DDL_EXPERIMENTS = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id       TEXT PRIMARY KEY,
    timestamp_utc       TEXT NOT NULL,
    phase               INTEGER,
    symbol              TEXT,
    global_trial_count  INTEGER,
    config_hash         TEXT,
    feature_set_hash    TEXT,

    train_start         TEXT,
    train_end           TEXT,
    val_start           TEXT,
    val_end             TEXT,
    test_start          TEXT,
    test_end            TEXT,

    -- Volatility head
    vol_rank_corr       REAL,
    vol_rank_corr_ci_lo REAL,
    vol_rank_corr_ci_hi REAL,
    vol_r2              REAL,

    -- Direction head
    dir_ic_spearman     REAL,
    dir_ic_ci_lo        REAL,
    dir_ic_ci_hi        REAL,
    dir_accuracy        REAL,
    dir_accuracy_ci_lo  REAL,
    dir_accuracy_ci_hi  REAL,
    dir_calibration_err REAL,

    -- Policy metrics
    policy_sharpe_0x    REAL,
    policy_sharpe_1x    REAL,
    policy_sharpe_2x    REAL,
    policy_max_dd_1x    REAL,
    policy_cagr_1x      REAL,

    -- Statistical gates
    dsr                 REAL,
    spa_pvalue          REAL,
    n_trials            INTEGER,

    -- Shadow (Phase 3)
    shadow_sharpe       REAL,
    shadow_days         INTEGER,

    -- Decision
    decision            TEXT,
    rejection_reason    TEXT,

    -- Freeform
    notes               TEXT,
    metrics_json        TEXT
);
"""

_DDL_FEEDBACK = """
CREATE TABLE IF NOT EXISTS feedback_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc   TEXT NOT NULL,
    symbol          TEXT,
    bar_ts          TEXT,
    feature_hash    TEXT,
    prediction      REAL,
    action          INTEGER,
    fill_price      REAL,
    realized_ret    REAL,
    label_resolved  INTEGER
);
"""

_GLOBAL_TRIAL_KEY = "global_trial_count"

_DDL_KV = """
CREATE TABLE IF NOT EXISTS kv_store (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class ExperimentRegistry:
    """SQLite-backed experiment registry."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or REGISTRY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(_DDL_EXPERIMENTS)
            conn.execute(_DDL_FEEDBACK)
            conn.execute(_DDL_KV)
            # Initialize global trial counter if absent
            conn.execute(
                "INSERT OR IGNORE INTO kv_store (key, value) VALUES (?, ?)",
                (_GLOBAL_TRIAL_KEY, "0"),
            )
            conn.commit()
        log.info("Registry ready: %s", self.db_path)

    # ------------------------------------------------------------------
    # Global trial counter
    # ------------------------------------------------------------------

    def next_trial(self) -> int:
        """Increment and return the global trial counter."""
        with sqlite3.connect(self.db_path) as conn:
            count = int(conn.execute(
                "SELECT value FROM kv_store WHERE key = ?", (_GLOBAL_TRIAL_KEY,)
            ).fetchone()[0])
            count += 1
            conn.execute(
                "UPDATE kv_store SET value = ? WHERE key = ?",
                (str(count), _GLOBAL_TRIAL_KEY),
            )
            conn.commit()
        return count

    def current_trial_count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            return int(conn.execute(
                "SELECT value FROM kv_store WHERE key = ?", (_GLOBAL_TRIAL_KEY,)
            ).fetchone()[0])

    # ------------------------------------------------------------------
    # Log experiment
    # ------------------------------------------------------------------

    def log_experiment(
        self,
        phase: int,
        symbol: str,
        config: dict,
        windows: dict,
        metrics: dict,
        decision: str,
        rejection_reason: str = "",
        notes: str = "",
    ) -> str:
        """
        Log one experiment trial.  Returns experiment_id.

        Parameters
        ----------
        config   : dict of learner/policy hyperparameters
        windows  : dict with train_start/end, val_start/end, test_start/end
        metrics  : flat dict of all computed metric values
        decision : 'promoted' | 'rejected' | 'baseline' | 'shadow'
        """
        exp_id        = str(uuid.uuid4())
        trial_count   = self.next_trial()
        config_hash   = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()[:16]
        feat_hash     = metrics.get("feature_set_hash", "")
        ts            = datetime.now(timezone.utc).isoformat()

        def _w(k: str) -> Optional[str]:
            v = windows.get(k)
            return str(v) if v is not None else None

        def _m(k: str) -> Optional[float]:
            v = metrics.get(k)
            return float(v) if v is not None else None

        row = (
            exp_id, ts, phase, symbol, trial_count, config_hash, feat_hash,
            _w("train_start"), _w("train_end"), _w("val_start"), _w("val_end"),
            _w("test_start"),  _w("test_end"),
            _m("vol_rank_corr"), _m("vol_rank_corr_ci_lo"), _m("vol_rank_corr_ci_hi"),
            _m("vol_r2"),
            _m("dir_ic_spearman"), _m("dir_ic_ci_lo"), _m("dir_ic_ci_hi"),
            _m("dir_accuracy"), _m("dir_accuracy_ci_lo"), _m("dir_accuracy_ci_hi"),
            _m("dir_calibration_err"),
            _m("policy_sharpe_0x"), _m("policy_sharpe_1x"), _m("policy_sharpe_2x"),
            _m("policy_max_dd_1x"), _m("policy_cagr_1x"),
            _m("dsr"), _m("spa_pvalue"), trial_count,
            _m("shadow_sharpe"), metrics.get("shadow_days"),
            decision, rejection_reason,
            notes, json.dumps(metrics),
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO experiments (
                    experiment_id, timestamp_utc, phase, symbol, global_trial_count,
                    config_hash, feature_set_hash,
                    train_start, train_end, val_start, val_end, test_start, test_end,
                    vol_rank_corr, vol_rank_corr_ci_lo, vol_rank_corr_ci_hi, vol_r2,
                    dir_ic_spearman, dir_ic_ci_lo, dir_ic_ci_hi,
                    dir_accuracy, dir_accuracy_ci_lo, dir_accuracy_ci_hi, dir_calibration_err,
                    policy_sharpe_0x, policy_sharpe_1x, policy_sharpe_2x,
                    policy_max_dd_1x, policy_cagr_1x,
                    dsr, spa_pvalue, n_trials,
                    shadow_sharpe, shadow_days,
                    decision, rejection_reason, notes, metrics_json
                ) VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                )""",
                row,
            )
            conn.commit()

        log.info(
            "Registry: trial=%d phase=%d %s decision=%s id=%s…",
            trial_count, phase, symbol, decision, exp_id[:8],
        )
        return exp_id

    # ------------------------------------------------------------------
    # Log feedback (Phase 3)
    # ------------------------------------------------------------------

    def log_feedback(
        self,
        symbol: str,
        bar_ts: str,
        feature_hash: str,
        prediction: float,
        action: int,
        fill_price: float,
        realized_ret: Optional[float] = None,
        label_resolved: bool = False,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO feedback_log (
                    timestamp_utc, symbol, bar_ts, feature_hash,
                    prediction, action, fill_price, realized_ret, label_resolved
                ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (ts, symbol, bar_ts, feature_hash, prediction, action,
                 fill_price, realized_ret, int(label_resolved)),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_experiments(
        self, phase: Optional[int] = None, symbol: Optional[str] = None, limit: int = 100
    ) -> list[dict]:
        q      = "SELECT * FROM experiments WHERE 1=1"
        params: list[Any] = []
        if phase is not None:
            q += " AND phase = ?"
            params.append(phase)
        if symbol:
            q += " AND symbol = ?"
            params.append(symbol)
        q += " ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(q, params).fetchall()]

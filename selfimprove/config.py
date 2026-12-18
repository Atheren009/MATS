"""
selfimprove/config.py — Pre-registered, frozen parameters.

ALL values below are locked before any results are seen.
Changing a value after seeing results = new trial, must be logged.
No Alpaca / broker dependency.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = Path(__file__).resolve().parent.parent          # b:\Order Router Python
DATA_DIR   = BASE_DIR / "Price Feed"
SI_DIR     = BASE_DIR / "selfimprove"
CACHE_DIR  = SI_DIR / "cache"          # parquet / npz feature caches
OUTPUT_DIR = SI_DIR / "output"         # per-phase result files
REGISTRY_DB = SI_DIR / "registry.db"  # experiment registry (SQLite)

for _d in [CACHE_DIR, OUTPUT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

SYMBOLS_PHASE1 = ["SPY", "QQQ"]          # Phase 1-3 symbols
SYMBOLS_PHASE2 = ["AAPL", "MSFT", "DIA"] # Added only after Phase 2 passes

CSV_PATHS: dict[str, Path] = {
    "SPY":  DATA_DIR / "SPY_1min_2024-2026.csv",
    "QQQ":  DATA_DIR / "QQQ_1min_2024-2026.csv",
    "AAPL": DATA_DIR / "AAPL_1min_2024-2026.csv",
    "MSFT": DATA_DIR / "MSFT_1min_2024-2026.csv",
    "DIA":  DATA_DIR / "DIA_1min_2024-2026.csv",
}

TIMEFRAME        = "15min"
SESSION_START_ET = (9, 30)   # hour, minute
SESSION_END_ET   = (16, 0)

# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

HOLDOUT_MONTHS      = 6      # last N months of common date range → locked holdout
MIN_TRAIN_MONTHS    = 9      # minimum training window before first WF test block
WF_TEST_BLOCK_MONTHS = 1     # walk-forward test block size
WF_INNER_VAL_MONTHS = 2      # inner validation = last N months of each train window

# ---------------------------------------------------------------------------
# Horizon & purge
# ---------------------------------------------------------------------------

H_BARS  = 6    # prediction horizon (15-min bars); 6 bars = 90 min ≤ session end
EMBARGO = H_BARS   # bars dropped after train end before val/test starts

# ---------------------------------------------------------------------------
# Features (pre-registered, causal, stationary)
# ---------------------------------------------------------------------------

LAG_RETURNS       = [1, 2, 3, 4, 6, 12]   # lags for log-return features
RVOL_WINDOWS      = [6, 12, 26, 52]       # realized vol rolling windows (bars)
ATR_PERIOD        = 14
VOLUME_RATIO_WIN  = 26                    # volume / rolling mean window
HMM_N_STATES      = 4
HMM_COVARIANCE    = "full"
HMM_N_ITER        = 100
HMM_RANDOM_STATE  = 42
HMM_FEATURES      = [                     # observation vector for HMM
    "log_ret_1",
    "atr_norm",
    "rvol_26",
    "hl_atr",
    "body_ratio",
    "vol_ratio",
]

# ---------------------------------------------------------------------------
# Learners (pre-registered grid — every config is a trial)
# ---------------------------------------------------------------------------

LEARNER_CONFIGS = [
    # tag, type, kwargs
    ("logistic_C01",  "logistic",  {"C": 0.1,  "max_iter": 500}),
    ("logistic_C1",   "logistic",  {"C": 1.0,  "max_iter": 500}),
    ("ridge_a1",      "ridge",     {"alpha": 1.0}),
    ("ridge_a10",     "ridge",     {"alpha": 10.0}),
    ("hgb_d2",        "hgb",       {"max_depth": 2, "max_iter": 200, "learning_rate": 0.05}),
    ("hgb_d3",        "hgb",       {"max_depth": 3, "max_iter": 200, "learning_rate": 0.05}),
]

# ---------------------------------------------------------------------------
# Cost model (assumption: 1.5 bps per side for equities)
# ASSUMPTION: Shorting allowed, no borrow cost modeled.
# ---------------------------------------------------------------------------

COST_BPS_PER_SIDE: dict[str, float] = {
    "SPY":  1.5,
    "QQQ":  1.5,
    "AAPL": 1.5,
    "MSFT": 1.5,
    "DIA":  1.5,
}
COST_MULTIPLIERS = [0, 1, 2]   # report at 0x, 1x, 2x costs

# ---------------------------------------------------------------------------
# Risk & Capital Configuration (pre-registered MATS parameters)
# ---------------------------------------------------------------------------

STARTING_EQUITY         = 5_000.00    # Starting equity: $5,000.00
RISK_FRACTION           = 0.01        # fraction of notional risked per trade (1% = $50.00)
RISK_BUDGET_DOLLARS     = 50.00       # $50.00 per trade
MAX_GROSS_EXPOSURE_PCT  = 1.00        # Maximum gross exposure: 100% ($5,000.00)
CASH_RESERVE_TARGET_PCT = 0.10        # Cash reserve target: 10% ($500.00)
MAX_DEPLOYABLE_CAPITAL  = 4_500.00    # Deployable capital: $4,500.00
EXECUTION_MODE          = "BACKTEST / PAPER TRADING ONLY"
LIVE_ORDERS_AUTHORIZED  = False       # Strictly no live orders authorized
DD_KILL_PCT             = 0.10        # 10% drawdown → flatten until next block
MAX_LEVERAGE_CAP        = 1.0         # Policy V max exposure cap (100% = 1.0x)

# ---------------------------------------------------------------------------
# Policy D thresholds (pre-registered, fixed before results)
# ---------------------------------------------------------------------------

DIR_EDGE_THRESHOLD = 0.55     # |predicted probability| must exceed this
ATR_STOP_MULT      = 1.5      # Policy D stop = 1.5 × ATR

# ---------------------------------------------------------------------------
# Policy V — volatility-managed exposure (pre-registered)
# ---------------------------------------------------------------------------

VOL_TARGET_ANNUAL  = 0.15     # annualized target volatility

# ---------------------------------------------------------------------------
# Phase 2 pass conditions (pre-registered)
# ---------------------------------------------------------------------------

VOL_HEAD_MIN_RANKCORR   = 0.05   # rank-corr vs trailing-vol benchmark, CI excludes 0
DIR_HEAD_MIN_IC         = 0.02   # Spearman IC, 95% CI excludes 0
DIR_HEAD_MIN_ACC_UPLIFT = 0.0    # directional accuracy strictly > majority baseline

# ---------------------------------------------------------------------------
# Phase 3 drift / retrain (pre-registered)
# ---------------------------------------------------------------------------

DRIFT_WINDOW_DAYS    = 20         # rolling window for IC / hit-rate monitoring
PH_DELTA             = 0.005      # Page-Hinkley sensitivity
PH_LAMBDA            = 0.001      # Page-Hinkley threshold
SHADOW_DAYS          = 40         # challenger shadow-trades before promotion eligible
MAX_RETRAINS_PER_BLOCK = 2        # cap retrains per WF block
MAX_CONSECUTIVE_REJECTS = 5       # hard stop → "no adaptable edge" flag
STALENESS_RETRAIN_BLOCKS = 6      # force retrain every N blocks regardless of drift

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

PERIODS_PER_YEAR    = 252 * 26    # 15-min equity: 6.5h × 4bars/h × 252 days
BOOTSTRAP_SEEDS     = 500         # null seeds for Policy D random-direction benchmark
BLOCK_BOOTSTRAP_N   = 1000
BLOCK_SIZE_BARS     = 26          # 1 trading day at 15-min = 26 bars

# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

GLOBAL_SEED = 42

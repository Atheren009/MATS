# MATS — Self-Improving Trading System Engineering Plan

> **Target Architecture:** Unattended closed-loop self-improving trading system unifying the Python `ml_system` + `order_router` stack (US equities/ETFs & Gold Futures) with the XAUUSD / MT4-MT5 / NLP roadmap from [trading_model_design.md](trading_model_design.md).
>
> **Core Rule:** Full automation never bypasses edge validation or hard risk limits. Every unattended retrain, feature change, strategy parameter update, or capital reallocation must pass causal out-of-sample verification, multiple-testing correction, shadow canary execution, and automated rollback guardrails.

---

## 1. Executive Summary & Design Goals

MATS already contains strong building blocks: a 4-state `GaussianHMM` regime classifier (`ml_system/models/hmm_regime.py`), a PyTorch LSTM confirmation filter (`ml_system/models/lstm_filter.py`), a multi-venue execution simulator (`order_router/`), a dynamic ATR/drawdown risk manager (`ml_system/execution/dynamic_risk.py`), a walk-forward DSR/SPA validation harness (`ml_system/validation.py`), and a multi-agent orchestration skeleton (`ml_system/orchestration/`).

However, **MATS is not yet self-improving**. Training, validation, execution, and orchestration are disconnected scripts (`train_combined.py`, `forward_test.py`, `trade_*.py`, `live_trade_dia.py`). There is no automated drift detection, no challenger-vs-champion evaluation loop, no shadow canary verification, no automatic rollback, and multiple silent lookahead/leakage bugs that must be fixed before unattended automation is safe.

### What "Self-Improving" Means Here
The target system runs an unattended, deterministic closed loop across six planes:
1. **Observe:** Stream live bars, broker fills, slippage, and macro events into an append-only telemetry store.
2. **Diagnose:** Separate *market regime shifts* (suppress/reweight strategies) from *intra-regime alpha decay*, *data/feature drift*, and *execution cost drift*.
3. **Hypothesize & Train:** Spawn bounded challenger models, strategy parameterizations, or execution configurations on strict causal rolling/expanding windows.
4. **Gate:** Validate challengers via leakage-free walk-forward testing, global multiple-testing correction (`DSR` with monotonic `global_trial_counter`), frequency-matched block-bootstrap `SPA`, cost stress tests (`1.5x` slippage/spread), and pairwise correlation checks.
5. **Shadow Canary & Atomic Promote:** Run winning challengers in parallel shadow/canary mode on live feeds; promote atomically only after live parity and expectancy checks clear, keeping `Champion_{t-1}` hot for 1-bar automatic rollback.
6. **Reallocate & Prune:** Dynamically tilt capital across uncorrelated funded agents by regime (with dwell-window anti-churning) and automatically demote or retire decaying agents.

---

## 2. Current-State Codebase Audit (Verified Gaps Blocking Autonomy)

Before building the automated loop, the following verified gaps in the existing codebase must be resolved:

| Area | Current State in MATS | Why It Blocks Unattended Self-Improvement |
|---|---|---|
| **Strategy Edge & Diversity** | `BaselineSignalGenerator._rsi_reversion` is disabled in `ml_system/signals/baseline_rules.py`, leaving only `_ema_crossover` in `trending` regime. Historical logs show `results/dia_trades.csv` at `-$2,516.28` across 36 trades (8 TP / 28 SL), `results/gc_trades.csv` at `+$41.80` across 17 trades (5 TP / 12 SL), and `results/qqq_trades.csv` at `+$3,684.81` after a `-$4,492.59` drawdown trough. | Re-training an HMM or LSTM on top of a single weak rule cannot manufacture persistent edge; unattended optimization requires a diversified pool of candidate alpha rules and calibrated meta-labeling. |
| **Non-Causal HMM Decoding** | `RegimeHMM.predict()` in `ml_system/models/hmm_regime.py` runs batch Viterbi decoding across the whole sequence. `predict_expanding()` exists only as an $O(T^2 D)$ diagnostic, while `validation.py`, `forward_test.py`, `trade_*.py`, and `live_trade_dia.py` still call `predict()`. | Batch Viterbi uses future bars to smooth past regime assignments, creating train-to-live mismatch and retroactive regime flips during live polling. |
| **LSTM Scaler Leakage & State Bug** | `SignalFilterLSTM.fit()` (`ml_system/models/lstm_filter.py`) calls `_scale_features(X, fit=True)` on `train + val` before splitting `split_idx`. Early stopping uses `best_state = self.model.state_dict().copy()` (shallow dict copy, mutated by subsequent epochs). | Validation loss is contaminated by future scaler stats, and early stopping does not actually restore the best epoch weights. |
| **LSTM Feature Schema & Live Dropna** | `DataLoader.compute_lstm_features()` (`ml_system/data/loader.py`) creates dynamic `pd.get_dummies(out["session"])` columns and shifts `close` by `-FORWARD_N_BARS` then runs `out.dropna()`. | Missing sessions in a live window cause `feature_cols` dimension mismatches; `dropna()` drops the latest 6 live bars needed for real-time inference. |
| **Statistical Gate Mismatches** | `ml_system/validation.py` checks `dsr > 0.95 and spa_p < 0.05` on daily-resampled PnL, while `ml_system/stats.py` `block_bootstrap_spa()` defaults to `block_size=96` (assuming 15-min bars). `ml_system/orchestration/orchestrator.py` uses `DSR_THRESHOLD = 0.0` and `SPA_THRESHOLD = 0.10`. `validation.py` also divides `daily_base > 0` win days by `n_trades_base` signals, hardcodes `QTY = 500`, and logs `log_likelihood=0.0, model_path=""`. | Daily folds with `< 96` days hit `t < block_size` and return `p = 1.0` unconditionally; mismatched gate thresholds and fixed share sizing distort promotion decisions. |
| **Disconnected Persistence & Restart State Loss** | Two isolated SQLite DBs exist: `ml_system/registry/retrain.db` (`RetrainLog`) and `ml_system/registry/agent_registry.db` (`AgentRegistry`). `Orchestrator._rebuild_allocator()` reloads funded IDs on startup without reloading `self._funded_returns` or `agent_regime_prefs`. | After a process restart, `correlation_gate` compares against an empty dict `{}` and `CapitalAllocator` loses all regime preferences. |
| **Execution & Risk Discrepancies** | `AlpacaPaperTrader.submit_signal()` blocks `ALPACA_EXTRA_SYMBOLS` (`QQQ`, `DIA`, `DAX`, `EWG`) via `if signal.symbol not in EQUITY_SYMBOLS`, and `check_drawdown()` compares raw Alpaca `$100K` equity to `PAPER_EQUITY = 5_000.0`. `live_trade_dia.py --live` routes to the simulated `OrderRouter` instead of Alpaca, and uses AAPL/MSFT/SPY majority voting despite `trade_dia.py` noting self-trained HMMs are superior. `ml_system/config.py` raises `RuntimeError` at import if Alpaca keys are unset, `detect_gpu()` uses `total_mem` instead of `total_memory`, and `codecheck.py` contains hardcoded API keys. | Offline tests and non-Alpaca tools fail to import config; live mode cannot trade extra ETFs or submit real paper orders; risk ceilings differ across `config.py` (5% DD / 0.25% risk) vs `DynamicRiskManager` (10% DD / 1.0% risk). |
| **Missing XAUUSD / MT5 / NLP Layers** | `trading_model_design.md` specifies MT4/MT5 ZeroMQ EA integration (OB/FVG/LSRR/LTZ export + `OnTradeTransaction()`) and FinBERT macro sentiment (`±2h` window), but neither exists in code. `AlpacaFetcher` falls back to `yfinance` for `GC`/`XAUUSD` (capped at 7d for 1m, 60d for 15m). | 60 days of 15m data is insufficient for walk-forward training, shadow validation, or reliable regime estimation on Gold/FX. |

---

## 3. Target Closed-Loop Architecture

```mermaid
flowchart TD
    MKT["Market Feeds: Alpaca WS/REST, Broker/Dukascopy FX-Gold, Macro Calendar"] --> DATA["Unified Data & Feature Store (Fixed Schema + Version Hash)"]
    DATA --> REGIME["Causal Online Regime Engine (O(T) HMM Forward Filter)"]
    DATA --> NLP["Causal Macro NLP Scorer (FinBERT, +/-2h Release Window)"]
    REGIME --> STRAT["Multi-Strategy Pool + Calibrated Meta-Labelers"]
    NLP --> STRAT

    STRAT -->|"Champion Signals"| EXEC["Execution Router & Broker Adapters (Alpaca / OrderRouter / MT5 ZMQ)"]
    STRAT -->|"Challenger Signals (No Capital)"| SHADOW["Shadow / Canary Evaluator"]

    EXEC -->|"Fills, Slippage, Realized R"| TELEM["Unified Telemetry & SQLite/WAL Ledger"]
    SHADOW -->|"Simulated/Paper Fills"| TELEM

    TELEM --> DRIFT["Drift & Decay Monitor (Page-Hinkley, PSI, Slippage Drift)"]
    DRIFT -->|"Regime Shift Only"| ALLOC["CapitalAllocator (Dwell-Windowed Reweighting)"]
    DRIFT -->|"Intra-Regime Decay / Data Drift / Schedule"| TRAIN["Automated Challenger Factory (Bounded Search + Cooldown)"]

    TRAIN --> GATES["Promotion Gate Pipeline: Leakage -> WF Cost Stress -> DSR/SPA -> Corr Gate"]
    GATES -->|"Pass"| SHADOW
    GATES -->|"Reject (Log n_trials)"| TELEM

    SHADOW -->|"Canary Pass"| PROMOTE["Atomic Champion Swap + Hot Rollback Snapshot"]
    PROMOTE --> ALLOC
    TELEM -->|"Post-Promotion Degradation"| ROLLBACK["Auto-Rollback to Champion_{t-1} & Agent Demotion"]
    ROLLBACK --> ALLOC
    TELEM -->|"Portfolio DD / Daily Loss Limit"| KILL["Global Hard Kill Switch (Halts All New Risk)"]
```

### 3.1 Non-Negotiable Safety Invariants for Unattended Automation
Because promotions and capital reallocations will run without human sign-off, these invariants must be enforced in code and verified by CI:
1. **Immutable Risk Envelope:** The self-improvement engine may tune signal thresholds, model weights, meta-filter cutoffs, routing strategies, and relative agent weights. It **cannot** modify `MAX_DRAWDOWN_PCT`, per-trade risk caps, daily loss limits, max leverage/notional caps, or kill-switch thresholds.
2. **Global Multiple-Testing Budget:** Every backtest evaluation or hyperparameter trial increments `global_trial_counter` atomically *before* DSR evaluation, preventing silent p-hacking by discarding failed trials.
3. **Retrain Cooldown & Thrash Prevention:** Enforce per-agent minimum retrain cooldowns (e.g., $\ge 5$ trading days or $\ge 25$ closed trades between promoted swaps) and a maximum candidate search budget per trigger.
4. **Atomic Swap + Hot Rollback Buffer:** Keep the previous Champion artifact (`champion_prev`) and its feature schema pinned. If a newly promoted Champion breaches early-life guardrails (e.g., drawdown $> 50\%$ of agent budget or Page-Hinkley trip within its first 20 live trades), revert automatically to `champion_prev` and quarantine the failed model lineage.
5. **Single Source of Causal Truth:** Training, backtesting, shadow evaluation, and live execution must invoke the **exact same** causal feature and online HMM filter functions—zero duplicated indicator or simulator loops across scripts.

---

## 4. Detailed Subsystem Specifications

### 4.1 Causal Regime & Feature Plane
1. **Online Causal HMM Filtering ($O(T)$):**
   - Replace batch Viterbi `RegimeHMM.predict()` in validation and live loops with a dedicated `predict_filter(df)` method running the HMM forward algorithm $\alpha_t(s) = P(z_t = s \mid x_{1:t})$ iteratively (or via `hmmlearn` forward lattice on causal prefixes with warm state initialization).
   - Keep `predict()` explicitly marked `offline_diagnostic_only=True` and enforce an assertion in `ValidationEngine` and `LiveEngine` so batch Viterbi cannot enter backtests or live trading.
   - **Label-Swap Protection:** When an HMM retrains automatically, match new hidden states to canonical labels (`trending`, `ranging`, `high_vol_breakout`, `low_liquidity`) using Hungarian assignment against the previous Champion's emission centroids `(mean_return, realised_vol, rel_volume)` AND verify post-assignment label agreement $> 75\%$ on the trailing overlap window before accepting the retrained HMM.
2. **Fixed-Schema Feature Store:**
   - Replace dynamic `pd.get_dummies(out["session"])` in `DataLoader.compute_lstm_features()` with explicit fixed category lists (`EQUITY_SESSIONS = ["pre_market", "regular", "after_hours", "closed"]`, `FX_SESSIONS = ["asian", "london", "ny", "low_liq"]`) and compute `feature_schema_hash` from ordered column names + versions.
   - Split feature calculation into `compute_inference_features(df, regimes)` (never computes future targets or drops live trailing rows) and `attach_training_targets(df, horizon_bars, tp_atr, sl_atr)` (training-only).
   - Add session-relative time features (time-in-session fraction `[0, 1]`, kill-zone flags) and structural features (rolling PDH/PDL distance, swing-high/low sweep distance in ATR units; plus EA-exported OB/FVG/sweep flags for XAUUSD).

### 4.2 Multi-Strategy Alpha Pool & Calibrated Meta-Labeling
Fixing single-strategy fragility requires decoupling **candidate signal generation** from **trade-quality filtering**:
1. **Modular `StrategyBase` Interface:**
   - Refactor `BaselineSignalGenerator` into pluggable regime-conditioned generators, keeping `ema_crossover_v2` as the permanent Phase 0 anchor baseline:
     - *Trend Continuation:* EMA crossover / Donchian or Keltner breakout aligned with higher-timeframe trend (`EMA200` / 1H slope).
     - *Mean Reversion (Redesigned):* Volatility-gated RSI/Z-score reversion requiring *exhaustion confirmation* (reversal bar close inside band, VWAP/PDL anchor, tighter time-stop instead of raw 2-bar RSI at 3:1 R:R).
     - *Liquidity Sweep / Structure (ICT/SMC):* Sweep of prior swing/session high-low followed by displacement back inside range (for XAUUSD via MQL5 EA export and equities via Python structural detector).
2. **Meta-Labeling Upgrade for `SignalFilterLSTM` (and Tabular GBDT Benchmark):**
   - Instead of predicting raw 6-bar return sign across every bar (`target = forward_return > 0`), predict **meta-label trade outcome**: given a candidate signal $(t, \text{direction}, \text{SL}, \text{TP})$, what is $P(\text{TP hit before SL net of estimated costs})$?
   - Compare lightweight `LSTMNet` (`BCEWithLogitsLoss`, `deepcopy` of best state, train-only `StandardScaler` fit inside each walk-forward fold) against a calibrated tabular challenger (e.g., Ridge / LightGBM / Logistic meta-model) on the same purged CV folds—simpler models often win on tabular event datasets with hundreds of signals rather than millions.
   - Calibrate predicted probabilities (isotonic or Platt scaling on a nested calibration slice) so `prob_thresh` directly controls expected trade value and dynamic bet sizing (fractional Kelly / confidence scaling within the fixed risk cap).

### 4.3 Drift & Decay Detection Engine (The Triggers)
Implement `ml_system/monitoring/drift_detector.py` tracking four distinct signals on every bar and closed trade:

| Trigger Type | Signal & Metric | Threshold / Rule | Automated Action |
|---|---|---|---|
| **Regime Transition (Not Decay)** | Online HMM posterior shift across `DWELL_WINDOW = 8` bars | Same rule in `CapitalAllocator` | Reallocate weights across funded strategies/agents; **do not retrain**. |
| **Extended Regime Shift** | Trailing 60-day KL/JS divergence of regime occupancy vs training distribution $> \tau_{\text{occ}}$ or new regime $> 70\%$ for $> N$ bars | Cooldown respected | Trigger full **HMM + Meta-Model challenger retrain** on shifted regime distribution. |
| **Intra-Regime Alpha Decay** | One-sided Page-Hinkley / ADWIN test on realized trade R-multiples & rolling 30-trade expectancy within an active regime; or LSTM Brier score drift $> +20\%$ vs OOS baseline | Minimum 20 closed trades since last retrain | Trigger **Meta-Model / Strategy Parameter challenger search** for that symbol/agent. |
| **Feature / Execution Cost Drift** | Population Stability Index (PSI $> 0.25$) on `HMM_FEATURES`; or 20-trade median realized slippage $> 1.5 \times$ `COST_MODEL` | Evaluated daily EOD | Trigger feature scaler refresh / cost-model recalibration / `OrderRouter` strategy re-benchmark. |

### 4.4 Automated Challenger Factory & Unified Validation Gates
Implement `ml_system/automation/challenger_pipeline.py` replacing ad-hoc validation scripts:
1. **Bounded Hypothesis Generator:**
   - Generates candidate challenger configs per trigger (e.g., rolling vs expanding training window lengths `[12m, 18m, full]`, feature subsets, regularized meta-model hyperparams, bounded signal filter thresholds).
   - Hard cap per trigger cycle (e.g., `MAX_TRIALS_PER_CYCLE = 12`), each trial logged to `global_trial_counter` before scoring.
2. **Purged & Embargoed Walk-Forward Backtest:**
   - Uses a single shared `BacktestSimulator` (eliminating duplicate simulation code across `validation.py`, `sweep_params.py`, `trade_*.py`, and `diagnose_qqq.py`).
   - Enforces **embargo gap** of `max(FORWARD_N_BARS, max_holding_bars)` between train and OOS folds so open trades/labels never leak across fold boundaries.
   - Simulates realistic position sizing via `DynamicRiskManager` (not fixed `QTY = 500`) and evaluates under both `1.0x` and `1.5x` modeled spread/slippage stress.
3. **Harmonized Quantitative Gates:**
   - **Frequency-Matched SPA:** Compute `block_bootstrap_spa()` on trade-level or bar-level returns with `block_size` dynamically sized to `min(target_block, max(5, len(series) // 10))` so short folds never silently return `1.0`.
   - **Unified Thresholds (Single Config Source):** Remove conflicting thresholds between `validation.py` (`dsr > 0.95`, `spa_p < 0.05`) and `orchestrator.py` (`0.0`, `0.10`). Standardize tiered promotion rules:
     - *Candidate → Shadow Canary:* Every walk-forward fold has positive expectancy, aggregate `DSR >= 0.50` (with global `n_trials`), `SPA p < 0.05` vs Phase 0 anchor, min trade count $\ge 30$ OOS trades, passes `1.5x` cost stress test, and passes `correlation_gate` ($|r| < 0.50$ against persisted funded return series).
     - *Shadow Canary → Funded Champion:* Runs live on real market ticks in parallel shadow mode for minimum `K = 15` shadow trades or `D = 14` calendar days with signal-timestamp parity, zero runtime exceptions, realized-vs-simulated slippage error within tolerance, and positive net shadow expectancy.

### 4.5 Execution & Multi-Platform Integration (Equities + `OrderRouter` + XAUUSD/MT5 + NLP)
1. **Execution Adapter Protocol (`ml_system/execution/adapters.py`):**
   - `OrderRouterSimAdapter`: Wraps `order_router.OrderRouter` (`SmartStrategy`, `TWAPStrategy`, `VWAPStrategy`, `BestPriceStrategy`) and fixes `Exchange(..., symbol=signal.symbol)`. Dynamically selects routing strategy per order size vs bar liquidity (`order_qty / bar_volume`) and logs implementation shortfall (IS) to calibrate simulated venue depth.
   - `AlpacaExecutionAdapter`: Replaces the broken split between `AlpacaPaperTrader` and `live_trade_dia.py`.
     - Supports all configured Alpaca symbols (`EQUITY_SYMBOLS + ALPACA_EXTRA_SYMBOLS`).
     - Enforces a **software virtual sub-account** (`virtual_equity = PAPER_EQUITY + realized_pnl + unrealized_pnl`) decoupled from Alpaca's default `$100K` balance so `check_drawdown()` works accurately.
     - Streams/polls 1-min bars into a bounded rolling buffer (max 30 trading days), reconciles actual bracket/trailing fills via Alpaca order callbacks/polling, and feeds real fill slippage back into `COST_MODEL`.
   - `MT5BridgeAdapter` (for `XAUUSD` / Forex):
     - Runs a local ZeroMQ (`DWX`-style REQ/REP + PUB/SUB) or authenticated local HTTP bridge between an MQL5 EA and Python.
     - MQL5 EA exports bar OHLCV + tick volume + deterministic ICT/SMC structural flags (Order Block proximity, FVG state, LSRR/LTZ sweeps) and `OnTradeTransaction()` execution reports.
     - Python risk model includes overnight swap/rollover accounting past `17:00 NY` and broker commission/spread structure.
     - Replace `yfinance` for `XAUUSD` training with a clean historical loader supporting Dukascopy tick-aggregated or MT5 exported 1m/15m CSV/Parquet archives.
2. **Phase 2 Macro NLP Pipeline (`ml_system/nlp/`):**
   - Scheduled economic calendar ingestion (FOMC, NFP, CPI, ECB, BoE) storing `(event_id, release_utc, available_utc, text, instrument_tags)`.
   - Pre-trained `ProsusAI/finbert` scoring cached to disk with strict causal gating: `sentiment_score = 0.0` outside `[available_utc, release_utc + 2h]`.
   - Tested as a standalone signal against the Phase 0 baseline in the automated Promotion Gate before being added to any model feature schema.

### 4.6 Unified Persistence & Multi-Agent Portfolio Orchestration
Consolidate `retrain.db` and `agent_registry.db` into a single SQLite database (`ml_system/registry/mats_state.db`, WAL mode, thread-safe access lock) with five normalized tables:
- `model_artifacts`: `model_id`, `symbol`, `role` (`hmm | meta_filter | strategy | nlp`), `lifecycle_state` (`candidate | shadow | champion | rollback_backup | retired`), `parent_model_id`, `feature_schema_hash`, `artifact_path`, `artifact_sha256`, `created_utc`, `promoted_utc`.
- `retrain_runs`: All `RetrainLog` provenance fields plus `global_trial_num`, `walk_forward_folds_json`, `cost_stress_1_5x_sharpe`, `dsr`, `spa_p`, `decision`, `rejection_reason`.
- `agent_lifecycle`: Extends `agent_registry` with `strategy_name`, `model_id`, `preferred_regimes_json`, `oos_return_series_path`, `live_return_series_path`, `current_weight`, `lifecycle_status` (`pending | backtested | shadow_canary | funded | degraded | demoted | retired | rejected`).
- `trade_ledger`: Every signal (accepted or filtered out, including shadow signals), entry/exit timestamps, expected vs actual fill prices, fees, slippage bps, R-multiple, regime, and `model_id`.
- `drift_and_audit_log`: Drift metric snapshots, retrain triggers, promotion/rollback events, and kill-switch trips.

**Orchestrator & Allocator Enhancements:**
- On startup, `Orchestrator.__init__()` reloads persisted `oos_return_series` + `live_return_series` and `preferred_regimes` from `mats_state.db` so restarts never wipe `correlation_gate` or `CapitalAllocator` history.
- Upgrade `CapitalAllocator` from rigid equal-weight-only to **volatility-targeted + performance-tilted regime allocation** (e.g., inverse-volatility base weights tilted by bounded exponentially-weighted Sharpe across matching-regime funded agents, always respecting `MAX_FUNDED_AGENTS` and `MAX_NOTIONAL_PCT`).
- Add automated **Agent Demotion**: if an active funded agent's rolling live drawdown breaches its per-agent limit or its post-promotion Page-Hinkley decay persists across two failed challenger cycles, transition it to `demoted` (`weight = 0.0`), free its slot in `MAX_FUNDED_AGENTS`, and notify the portfolio allocator.

---

## 5. Phased Implementation Roadmap

### Phase 0 — Core Correctness, Leakage Removal & Repo Hygiene
**Goal:** Eliminate all lookahead, leakage, crash-on-import, and credential risks before any automation runs.
- [ ] **Security & Config:** Remove hardcoded keys from `codecheck.py` and rotate credentials; make `ALPACA_API_KEY`/`ALPACA_SECRET_KEY` lazy-loaded in `ml_system/config.py` (only required when `AlpacaFetcher` or `AlpacaExecutionAdapter` connects); fix `detect_gpu()` `total_mem` -> `total_memory`.
- [ ] **Causal HMM:** Implement `RegimeHMM.predict_filter()` ($O(T)$ causal forward filtering) and disallow batch `predict()` in backtesting/live paths.
- [ ] **LSTM & DataLoader Fixes:** Fix `DataLoader.compute_lstm_features()` fixed one-hot session schema and split target generation from live inference; fix `SignalFilterLSTM.fit()` train-only scaling, `copy.deepcopy` of `best_state`, and `BCEWithLogitsLoss`.
- [ ] **Unified Simulator & Stats Fixes:** Extract a single `BacktestSimulator` shared across validation and scripts; fix `block_bootstrap_spa()` `block_size` mismatch on daily vs 15m returns; harmonize `DSR` and `SPA` thresholds in `config.py`; integrate `DynamicRiskManager` sizing into validation instead of `QTY = 500`.
- [ ] **Persistence & Adapter Fixes:** Unify `retrain.db` + `agent_registry.db` into `mats_state.db` (WAL mode); fix `Orchestrator` reload on restart; fix `AlpacaPaperTrader` symbol whitelist and virtual equity drawdown calculation.
- [ ] **Regression Test Gate:** Expand `tests/` to verify causal HMM equivalence (`predict_filter` bar $t$ invariance when bars $> t$ are mutated), zero scaler leakage, fixed LSTM schema, and orchestrator restart persistence.

### Phase 1 — Strategy Diversification & Calibrated Meta-Labeling
**Goal:** Establish genuine, diversified statistical edge across assets before enabling unattended retraining.
- [ ] **Refactor Signal Layer:** Introduce `StrategyBase` registry (`ema_crossover_v2`, volatility-gated mean reversion, liquidity-sweep/breakout) across `AAPL`, `MSFT`, `SPY`, `QQQ`, `DIA`, `DAX`, `EWG`.
- [ ] **Meta-Labeling Pipeline:** Train and benchmark calibrated `SignalFilterLSTM` vs Ridge/GBDT meta-labelers predicting `P(TP before SL net of costs)` with purged/embargoed walk-forward CV.
- [ ] **Prune Negative Expectancy:** Run the unified validator across all symbols; only symbols/strategies passing `DSR`, `SPA`, and `1.5x` cost stress advance to Phase 2 shadow trading.

### Phase 2 — Unattended Drift Monitor, Challenger Factory & Shadow Promotion
**Goal:** Activate the closed-loop self-improvement cycle in unattended paper/shadow mode.
- [ ] **Drift & Decay Engine:** Deploy `DriftMonitor` (Page-Hinkley/ADWIN on realized R, PSI on features, regime-occupancy KL divergence, slippage drift) writing to `drift_and_audit_log`.
- [ ] **Automated Challenger Runner:** Implement scheduled + event-triggered challenger training with `global_trial_counter` accounting, cooldown timers, and HMM label-stability matching.
- [ ] **Shadow Canary Runner:** Run promoted challengers concurrently on live market feeds in shadow mode (`trade_ledger.is_shadow = 1`), measuring live vs simulated expectancy and slippage parity.
- [ ] **Atomic Swap & Auto-Rollback:** Implement automated promotion from `shadow_canary` -> `funded` champion and automated instant rollback to `champion_prev` on post-promotion guardrail breach.

### Phase 3 — Autonomous Multi-Agent Portfolio & Self-Improving Execution
**Goal:** Optimize capital across uncorrelated funded agents and continuously calibrate execution routing.
- [ ] **Portfolio-Level Orchestration:** Enable dynamic `CapitalAllocator` with regime-conditioned volatility-targeted weights, rolling live+OOS correlation gating, and automated demotion/slot replacement of decaying agents.
- [ ] **Self-Improving `OrderRouter`:** Feed realized Alpaca fill slippage back into `COST_MODEL` and dynamically select routing strategies (`BestPrice`, `TWAP`, `VWAP`, `SmartStrategy`) by bar liquidity and spread state.

### Phase 4 — XAUUSD / MT5 Bridge & Phase 2 Macro NLP Integration
**Goal:** Extend the validated self-improving loop to Gold/Forex (`XAUUSD`) and scheduled macro news.
- [ ] **Historical FX/Gold Data Pipeline:** Integrate multi-year 1m/15m Dukascopy/broker history for `XAUUSD`, `EURUSD`, `GBPUSD` alongside swap/rollover cost modeling past 17:00 NY.
- [ ] **MQL5 EA Bridge:** Build ZeroMQ/REST bridge consuming live bars + EA-computed ICT/SMC structural flags (`OB`, `FVG`, `LSRR`, `LTZ`) and ingesting `OnTradeTransaction()` trade telemetry.
- [ ] **Macro NLP Layer:** Deploy FinBERT event scorer for FOMC/NFP/CPI/ECB/BoE with strict `[available_utc, release_utc + 2h]` causal window; gate standalone edge first via the Promotion Engine before merging into meta-features.

### Phase 5 — Continuous Production Hardening & Observability
**Goal:** Long-term unattended reliability, auditability, and resilience.
- [ ] **Automated Daily/Weekly Reports:** Generate markdown/CSV attribution reports (strategy PnL by regime, drift scores, challenger rejections, shadow vs live slippage gap, trial budget burn).
- [ ] **Chaos & Fault-Injection Testing:** Automated tests simulating stale/missing Alpaca feeds, NaN bars, ZMQ bridge disconnects, mid-trade process restarts, and synthetic regime crashes.

---

## 6. Unattended Failure Modes & Guardrails Matrix

| Failure Mode | Potential Consequence in Unattended Loop | Required Architectural Guardrail |
|---|---|---|
| **Multiple-Testing Alpha Burn** | Repeated drift-triggered retrains fit noise and find false "winners." | Monotonic `global_trial_counter` across all runs; max trial budget per trigger; per-agent promotion cooldowns; strict `1.5x` cost stress gate. |
| **HMM Label Permutation on Retrain** | State 0 ("trending") flips with State 2 ("high_vol_breakout"), inverting trade logic. | Hungarian centroid alignment against champion HMM + minimum overlap agreement (`> 75%`) + fallback to Champion if failed. |
| **Feedback Loop / Poisoned Labels** | Retraining on a distorted low-liquidity outage or bad broker fill skews future models. | Quarantine anomalous bars/fills (`volume == 0`, stale timestamps, spread $> 5\times$ median) before ingestion into training/drift windows. |
| **Thrashing Between Champion & Challenger** | Frequent small flips incur spread/turnover costs and destabilize allocation. | `DWELL_WINDOW = 8` for allocation; minimum expectancy delta (`SPA p < 0.05`) + minimum 15-trade shadow canary before promotion. |
| **Correlated Drawdown Across ETFs** | `SPY`, `QQQ`, and `DIA` crash simultaneously in a macro shock, bypassing single-agent risk caps. | Enforce `correlation_gate` (`|r| < 0.50`) on rolling returns AND a single portfolio-wide mark-to-market drawdown kill switch (`Orchestrator.trip_kill_switch`). |
| **Post-Promotion Regression** | A model passes backtest & shadow but degrades immediately on full capital. | Automatic rollback monitor on the first 20 live trades; auto-reverts to `champion_prev` and marks the failed candidate `retired`. |

---

## 7. Phase-Exit Acceptance Criteria

Each phase is complete only when all corresponding checks pass automatically:
- **Phase 0 Exit:** All existing and new `pytest` suites pass offline (no Alpaca keys required); `predict_filter` passes causal-prefix invariance test; `SignalFilterLSTM` passes zero-leakage and fixed-schema tests; `Orchestrator` passes restart state recovery test.
- **Phase 1 Exit:** At least two distinct strategy/asset pairs clear purged walk-forward validation (`DSR >= 0.50` with cumulative `global_trial_counter`, `SPA p < 0.05`, positive PnL under `1.5x` cost stress, `|r| < 0.50` pairwise correlation).
- **Phase 2 Exit:** End-to-end automated simulation injects synthetic intra-regime decay, triggers challenger training, passes validation gates, executes $\ge 15$ shadow trades, promotes atomically, and passes a separate fault-injected auto-rollback test.
- **Phase 3 Exit:** Multi-agent live paper run completes $\ge 30$ trading days with zero unhandled exceptions, live-vs-shadow slippage delta within modeled tolerance, and automatic agent demotion verified in replay.
- **Phase 4 Exit:** `XAUUSD` MT5 bridge passes live telemetry round-trip and swap accounting tests; NLP FinBERT module passes standalone causal SPA gate before feature fusion.

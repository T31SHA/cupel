# Project Cupel

Anti-overfitting systematic quantitative equity and climate/geospatial market prediction platform built on strict bitemporal point-in-time (PIT) engineering and research-to-live code parity.

## Architecture Overview (Phases 0–4)

| Phase | Package(s) | Core Capabilities & Hard Gates |
|---|---|---|
| **Phase 0: Bitemporal PIT Core** | `cupel.data`, `cupel.schemas`, `cupel.config` | Immutable Parquet data lake (`prices`, `fundamentals`, `sp500`, `actions`, `tickers`, `macro`), SHA-256 manifests, Sharadar Direct + ALFRED ingestors, 12-year deterministic synthetic PIT lake, DuckDB `ASOF JOIN` panel builder, strict T+1 (`available_time <= decision_time`) filtering, and Pandera QA (**Hard Gate 0**). |
| **Phase 1: GBDT Alpha & Anti-Overfitting Validation** | `cupel.features`, `cupel.models`, `cupel.validation` | Cross-sectional sector-neutralized & Gauss-Rank equity/fundamental/ALFRED features, expanding/rolling `WalkForwardGBDTEnsemble` (LightGBM + XGBoost) with purge gap and sealed vault evaluation, Polars/NumPy daily panel simulator, `CombinatorialPurgedCV`, CSCV/PBO, `N_eff`-adjusted DSR (`TrialLedger`), and FF5+Mom HAC attribution (**Hard Gate 1**). |
| **Phase 2: Portfolio Optimization & Execution OMS** | `cupel.portfolio`, `cupel.execution` | Single-stage Ledoit-Wolf shrinkage SLSQP optimizer enforcing Stage 1 mandate constraints (15–35 names, `<=5%` single name, `<=20%` sector, `<=1.5x` gross leverage, `SPY` beta hedge), no-trade bands, crash-durable SQLite `RiskSupervisor` kill-switches (`-2%` daily halt, `-8%` soft de-risk, `-12%` hard flatten), `ExecutionReconciler`, `PaperBrokerAdapter`, and `IBKRProAdapter` (`ib_async`, IBKR Pro Tiered fees) (**Hard Gate 2**). |
| **Phase 3: Alternative Data, DL Vol & Track B Geospatial ML** | `cupel.signals` | SEC 8-K `Filing8KExtractor` with strict LLM knowledge-cutoff guard + FinBERT/lexicon scorer, causal `TemporalVolForecaster` (multi-horizon quantile vol + regime exposure throttles), NASA POWER climate client & Track B Africa/EM/commodity geospatial alpha signals (`EZA`, `AFK`, `GLD`, `DBC`, `DBA`, `EWZ`), and OLS-orthogonal signal blending (**Hard Gate 3**). |
| **Phase 4: B2B Analytics Portal, CLI & Ops** | `cupel.api`, `cupel.cli`, `cupel.dashboard`, `docker/` | FastAPI B2B portal (`/health`, `/metrics`, `/v1/universe`, `/v1/pit/audit`, `/v1/gates/summary`, `/v1/signals/latest`, `/v1/portfolio/target`, `/v1/risk/status`, `/v1/risk/kill-switch`, `/v1/analytics/drift`), PSI/KS/rolling-60d IC drift monitors, Prometheus metrics, Typer + Rich CLI (`cupel`), Streamlit Quant Lab dashboard, and multi-stage Docker Compose stack (**Hard Gate 4**). |

## Quickstart

### 1. Install dependencies & run the full test suite

```bash
uv sync
uv run ruff check src tests
uv run pytest -v
```

### 2. Run the offline CLI workflow

```bash
# Generate synthetic PIT lake & verify Hard Gate 0
uv run cupel init-synthetic
uv run cupel pit-audit

# Run the complete offline Phases 0-4 pipeline and write portal artifacts
uv run cupel run-e2e

# Inspect PIT manifests, kill-switch status, and saved artifacts
uv run cupel status

# Serve the FastAPI B2B analytics & risk portal on http://0.0.0.0:8000
uv run cupel serve-api --host 0.0.0.0 --port 8000
```

### 3. Optional extras

```bash
uv sync --extra dl      # PyTorch backend for TemporalVolForecaster
uv sync --extra nlp     # HuggingFace Transformers backend for FinBERTScorer
uv sync --extra broker  # ib_async for live/paper IBKR Pro execution
uv sync --extra ui      # Streamlit + Plotly Quant Lab dashboard
uv sync --extra mlops   # MLflow, SHAP, Optuna
```

### 4. Docker Compose

```bash
# Core API portal only (http://localhost:8000)
docker compose -f docker/docker-compose.yml up --build

# Full ops stack (API + Prometheus :9090 + Grafana :3000 + TimescaleDB :5432)
docker compose -f docker/docker-compose.yml --profile ops up --build
```

## Required Environment Variables for Live Onboarding

Create a `.env` file (or export in your deployment environment) before switching from the offline synthetic lake and paper broker to live feeds and brokerage execution:

| Variable | Purpose | Notes |
|---|---|---|
| `SHARADAR_API_KEY` | Sharadar Direct Full-History API key (`SEP`, `SFP`, `SF1`, `SP500`, `ACTIONS`, `TICKERS`, `EVENTS`) | Also supported as `CUPEL_SHARADAR_API_KEY` via `CupelSettings`. |
| `FRED_API_KEY` | St. Louis Fed ALFRED / FRED API key (free) for true vintage macro series | Also supported as `CUPEL_FRED_API_KEY` via `CupelSettings`. |
| `IBKR_HOST` | IBKR Gateway / TWS host address (e.g. `127.0.0.1`) | Used by `IBKRConfig` / `IBKRProAdapter` (`ib_async`). |
| `IBKR_PORT` | IBKR Gateway / TWS port (`4002` Gateway Paper, `4001` Gateway Live, `7497` TWS Paper, `7496` TWS Live) | Start on paper port `4002` and verify Hard Gate 2 slippage parity before live trading. |
| `CUPEL_API_KEY` | Shared secret enforced via `X-Cupel-API-Key` header on `/v1/*` routes | Open in local dev when unset; required in staging/production. `/health` and `/metrics` remain open for probes. |
| `CUPEL_DATA_DIR` / `CUPEL_ARTIFACTS_DIR` | Override default `data/pit` and `artifacts` directories | Defaults work out-of-the-box locally and inside Docker (`/app/data/pit`, `/app/artifacts`). |

## Test Suites

- `tests/test_pit_gate.py` — Hard Gate 0 bitemporal PIT, survivorship, restatement, T+1, and SHA-256 manifest verification.
- `tests/test_phase1_alpha.py` — Cross-sectional features, walk-forward GBDTs, panel backtest, CPCV/PBO, DSR, and FF5+Mom attribution.
- `tests/test_phase2_portfolio_exec.py` — Ledoit-Wolf optimizer, Stage 1 constraints, kill-switch persistence, paper & IBKR Pro execution, Hard Gate 2.
- `tests/test_phase3_signals.py` — 8-K NLP cutoff guard, FinBERT/lexicon scoring, temporal vol quantiles, NASA POWER / Track B geospatial ML, Hard Gate 3.
- `tests/test_phase4_api_cli.py` — FastAPI routes, API key auth, PSI/KS/IC drift telemetry, Prometheus metrics, Typer CLI, dashboard lazy imports.
- `tests/test_e2e_pipeline.py` — Full cross-phase Phases 0–4 end-to-end integration and `cupel run-e2e` verification.

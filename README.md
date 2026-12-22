# Project Cupel

Offline research scaffold for a systematic equity and climate/geospatial platform. The code implements Phases 0–4 on a synthetic bitemporal lake and a paper broker. It is not live-onboarding ready.

## Current synthetic Hard Gate results

These figures are from `uv run cupel init-synthetic` (seed 42, 60 names, 2013–2025) followed by `uv run cupel run-e2e` with the sealed vault at `2024-01-01`. Thresholds were not changed.

| Gate | Result | What was measured |
|---|---|---|
| **Hard Gate 0** | PASS | SHA-256 manifests and Pandera QA on the synthetic lake, including `events`. |
| **Hard Gate 1** | FAIL | `run-e2e` Stage 1 optimizer book, pre-vault walk-forward: net Sharpe **0.291**, DSR **0.825**, PBO **0.633**, FF5+Mom alpha t-stat **0.518**. The research `run_phase1_pipeline` path on the same lake also FAIL: Sharpe **0.088**, DSR **0.607**, PBO **0.562**, FF5 t **-0.285**. Thresholds remain Sharpe ≥ 1.0, DSR ≥ 0.95, PBO ≤ 0.10, FF5 t ≥ 2.5. Vault Sharpe is diagnostic only (`run-e2e` 0.890; Phase 1 pipeline 0.917). |
| **Hard Gate 2** | FAIL | Paper realized slippage **1.607 bps** vs Phase 1 backtest expected slippage **0.033 bps** (relative deviation **4711.86%**, tolerance ±15%). Expected cost is not a replay of the paper broker formula. |
| **Hard Gate 3** | FAIL | Sharpe lift **+0.001** and MaxDD reduction **8.3%**. Thresholds remain Sharpe lift ≥ 0.15 or MaxDD reduction ≥ 15%. |

A FAIL on synthetic data is the current recorded result. Do not treat it as a live promotion.

## Architecture Overview (Phases 0–4)

| Phase | Package(s) | What the code does today |
|---|---|---|
| **Phase 0: Bitemporal PIT Core** | `cupel.data`, `cupel.schemas`, `cupel.config` | Immutable Parquet lake (`prices`, `fundamentals`, `sp500`, `actions`, `tickers`, `events`, `macro`), SHA-256 manifests, fixture Sharadar/ALFRED ingest, 12-year synthetic lake, DuckDB `ASOF JOIN` panel builder, T+1 visibility, ticker history keyed by `permaticker`, Hard Gate 0. |
| **Phase 1: GBDT Alpha & Validation** | `cupel.features`, `cupel.models`, `cupel.validation` | Cross-sectional features, walk-forward LightGBM+XGBoost, sealed vault, Stage 1 optimizer backtest for Hard Gate 1, CPCV diagnostic with purge ≥ horizon+1 and embargo ≥ 21, TrialLedger DSR/PBO, FF5+Mom attribution. |
| **Phase 2: Portfolio & Paper OMS** | `cupel.portfolio`, `cupel.execution` | Ledoit-Wolf SLSQP optimizer (15–35 names, 5% / 20% / 1.5x caps, SPY hedge), SQLite `RiskSupervisor`, fill-ledger restore for `PaperBrokerAdapter`, Hard Gate 2 vs the backtest cost model. `IBKRProAdapter` is present and reads `IBKR_HOST` / `IBKR_PORT`; live sessions are not part of the offline path. |
| **Phase 3: Alt Data & Track B** | `cupel.signals` | Historical 8-K NLP from `events`, expanding as-of vol throttle applied to exposure after ranking, Track B climate scores mapped onto overlapping equity sectors, Hard Gate 3. |
| **Phase 4: Portal, CLI & Ops** | `cupel.api`, `cupel.cli`, `cupel.dashboard` | FastAPI portal, Prometheus metrics, Typer CLI, Streamlit dashboard. Portal kill-switch reads and writes the same SQLite state as `RiskSupervisor`. Docker Compose exists in-tree and is unused by the offline workflow. |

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

# Ingest local fixture files only. These commands do not call Sharadar or FRED.
uv run cupel ingest-sharadar --table SEP --path path/to/SEP.csv --data-dir data/pit
uv run cupel ingest-alfred --path path/to/cpi.json --series CPIAUCSL --data-dir data/pit

# Offline Phases 0-4 runner. Synthetic Hard Gate 1/2/3 currently record FAIL.
uv run cupel run-e2e

uv run cupel status
uv run cupel serve-api --host 0.0.0.0 --port 8000
```

### 3. Optional extras

```bash
uv sync --extra dl      # PyTorch backend for TemporalVolForecaster
uv sync --extra nlp     # HuggingFace Transformers backend for FinBERTScorer
uv sync --extra broker  # ib_async for IBKR Pro; unused until a paper Gateway session exists
uv sync --extra ui      # Streamlit + Plotly Quant Lab dashboard
uv sync --extra mlops   # MLflow, SHAP, Optuna
```

## Environment variables

Copy `.env.example` for local names. Do not commit secrets. Live vendor keys are not required for the offline lake, tests, or `run-e2e`.

| Variable | Purpose | Notes |
|---|---|---|
| `SHARADAR_API_KEY` | Sharadar credential alias | Also `CUPEL_SHARADAR_API_KEY`. Unused by fixture ingest. Live endpoint confirmation still waits on a real key. |
| `FRED_API_KEY` | ALFRED / FRED credential alias | Also `CUPEL_FRED_API_KEY`. Unused by JSON fixture ingest. |
| `IBKR_HOST` | IBKR Gateway / TWS host | Also `CUPEL_IBKR_HOST`. Loaded by `IBKRConfig`. |
| `IBKR_PORT` | IBKR Gateway / TWS port | Also `CUPEL_IBKR_PORT`. |
| `CUPEL_API_KEY` | Optional `X-Cupel-API-Key` on `/v1/*` | Open in local dev when unset. |
| `CUPEL_DATA_DIR` / `CUPEL_ARTIFACTS_DIR` | Lake and artifact directories | Defaults: `data/pit`, `artifacts`. |

## Test Suites

- `tests/test_pit_gate.py` — Hard Gate 0, ticker reuse, future perturbation of tickers/ACTIONS, env aliases, SEP+SFP merge.
- `tests/test_phase1_alpha.py` — Features, walk-forward GBDTs, optimizer Gate 1 path, CPCV diagnostic settings, honest synthetic Gate 1 FAIL.
- `tests/test_phase2_portfolio_exec.py` — Optimizer caps, kill-switch persistence, paper and IBKR adapter contracts, Hard Gate 2 unit cases.
- `tests/test_phase3_signals.py` — 8-K cutoff, vol throttle recorded without rescaling ranks, Track B helpers, Hard Gate 3 boundaries.
- `tests/test_phase4_api_cli.py` — FastAPI routes, auth, drift, CLI, dashboard imports.
- `tests/test_e2e_pipeline.py` — Cross-phase integration and `cupel run-e2e`. Gate 1/3 FAIL on the synthetic path; Gate 2 is scored against the backtest cost model and is not required to pass.
- `tests/test_improvement_regressions.py` — Paper-broker restart, omitted sector map, daily kill without SOD NAV, circular Gate 2 contrast, rank-changing blend, 15-name 5% cap, portal kill-switch vs reconciler, fixture ingest CLI.

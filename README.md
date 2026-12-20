# Cupel

Anti-overfitting systematic quantitative equity and climate/geospatial market prediction platform.

## Locked Architecture Baseline

- **PIT Data Stack:** Sharadar Direct Full-History (`SEP`, `SFP`, `SF1` `ARQ`/`ART`, `SP500`, `ACTIONS`, `TICKERS`, `EVENTS`) + free ALFRED vintage macro series.
- **Phase 0 Core:** Python 3.12+ (`uv`), DuckDB, Polars, immutable Parquet partitions, SHA-256 manifests, Pandera QA, and automated `pytest` Hard Gate 0 PIT tests.
- **Stage 1 Mandate ($10k–$25k):** Concentrated long-only / long-biased equity book (15–35 names) + `SPY` beta hedge (`<=5%` single name, `<=20%` sector, `<=1.5x` Reg-T gross leverage).
- **Phase 2 Execution:** Broker-agnostic core targeting IBKR Pro (Tiered) via `ib_async`.
- **Track B Moat (Phase 2–3):** Climate/geospatial ML signals applied to liquid Africa-linked and global commodity/EM equities and ETFs.

## Quickstart

```bash
uv sync
uv run pytest -v
```

## Package Layout

- `src/cupel/config.py` — Canonical `CupelSettings` (Pydantic `BaseSettings`).
- `src/cupel/schemas.py` — Frozen Pydantic contracts and Parquet column constants shared across Phases 0–4.
- `src/cupel/data/` — Phase 0 bitemporal PIT core (`PITStore`, `SharadarIngestor`, `AlfredIngestor`, Pandera QA, synthetic PIT lake generator).
- `src/cupel/{features,models,validation,portfolio,execution,signals,api}/` — Subpackage boundaries for Phases 1–4.
- `tests/test_pit_gate.py` — Hard Gate 0 automated PIT verification suite.

"""Project Cupel command-line interface built with Typer and Rich."""

from __future__ import annotations

import json
import math
import os
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import polars as pl
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from cupel.api.service import CupelPortalService, _atomic_write_json
from cupel.config import CupelSettings
from cupel.data import (
    AlfredIngestor,
    PITStore,
    SharadarIngestor,
    generate_synthetic_pit_lake,
    run_pit_qa,
)
from cupel.execution import ExecutionReconciler, PaperBrokerAdapter, evaluate_hard_gate_2
from cupel.features import build_cross_sectional_features
from cupel.models import GBDTHyperparameters, WalkForwardGBDTEnsemble
from cupel.portfolio import RiskSupervisor, optimize_portfolio
from cupel.schemas import (
    HEDGE_TICKER,
    TABLE_EVENTS,
    TABLE_PRICES,
    AlphaPrediction,
    ValidationSummary,
)
from cupel.signals import (
    Filing8KExtractor,
    TemporalVolForecaster,
    blend_orthogonal_signals,
    build_geospatial_alpha_signals,
    build_pit_nlp_features,
    evaluate_hard_gate_3,
    generate_synthetic_climate_grid,
    to_alpha_predictions,
)
from cupel.signals.geospatial import map_track_b_geo_to_equities
from cupel.validation import (
    TrialLedger,
    build_synthetic_ff5_mom_factors,
    compute_deflated_sharpe,
    compute_effective_trials,
    compute_ff5_mom_attribution,
    compute_pbo,
    evaluate_hard_gate_1,
    run_panel_backtest,
)
from cupel.validation.gates import cpcv_diagnostic
from cupel.validation.simulator import expected_backtest_slippage_bps

app = typer.Typer(
    name="cupel",
    help="Project Cupel: PIT data lake, Hard Gate QA, end-to-end pipeline, and B2B API portal CLI.",
    no_args_is_help=True,
)
console = Console()


def _resolve_settings(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> CupelSettings:
    base = CupelSettings()
    updates: dict[str, Path] = {}
    if data_dir is not None:
        updates["data_dir"] = data_dir
    if artifacts_dir is not None:
        updates["artifacts_dir"] = artifacts_dir
    return base.model_copy(update=updates) if updates else base


def _standardize_pred_column(preds: pl.DataFrame, col: str) -> pl.DataFrame:
    mean_e = pl.col(col).mean().over("date")
    std_e = pl.col(col).std().over("date")
    return preds.select(["date", "permaticker", col]).with_columns(
        pl.when(std_e.is_not_null() & (std_e > 1e-12))
        .then((pl.col(col) - mean_e) / std_e)
        .otherwise(0.0)
        .alias("score")
    )


def _build_returns_history(
    panel: pl.DataFrame,
    spy_prices: pl.DataFrame | None,
    *,
    as_of_date: date,
    lookback_days: int = 252,
) -> tuple[pl.DataFrame, np.ndarray | None, dict[str, float]]:
    """Construct wide daily equity returns, aligned SPY returns, and latest close prices."""
    eq_hist = (
        panel.filter(pl.col("date") <= as_of_date)
        .select(["date", "ticker", "close", "closeadj"])
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("closeadj").pct_change().over("ticker").fill_null(0.0).alias("ret")
        )
    )

    latest_eq = (
        eq_hist.group_by("ticker")
        .agg(pl.col("close").last().alias("close"))
        .iter_rows(named=True)
    )
    live_prices: dict[str, float] = {
        str(row["ticker"]): float(row["close"]) for row in latest_eq if row["close"] is not None
    }

    wide_eq = (
        eq_hist.select(["date", "ticker", "ret"])
        .pivot(on="ticker", index="date", values="ret", aggregate_function="last")
        .sort("date")
        .tail(lookback_days)
    )

    spy_ret_arr: np.ndarray | None = None
    if spy_prices is not None and not spy_prices.is_empty():
        spy_hist = (
            spy_prices.filter(pl.col("date") <= as_of_date)
            .select(["date", "close", "closeadj"])
            .sort("date")
            .with_columns(pl.col("closeadj").pct_change().fill_null(0.0).alias(HEDGE_TICKER))
        )
        if not spy_hist.is_empty():
            live_prices[HEDGE_TICKER] = float(spy_hist["close"][-1])
            joined = wide_eq.join(
                spy_hist.select(["date", HEDGE_TICKER]),
                on="date",
                how="left",
            ).with_columns(pl.col(HEDGE_TICKER).fill_null(0.0))
            spy_ret_arr = joined[HEDGE_TICKER].to_numpy().astype(np.float64, copy=False)
            wide_eq = joined

    return wide_eq, spy_ret_arr, live_prices


def _expanding_vol_throttle(
    spy_prices: pl.DataFrame,
    *,
    seed: int,
    refit_every: int = 21,
) -> pl.DataFrame:
    """Fit the vol model on an expanding window and score only dates known at each refit."""
    dates = spy_prices["date"].unique().sort().to_list()
    rows: list[dict[str, object]] = []
    model = TemporalVolForecaster(backend="har_quantile", random_state=seed)
    last_fit_idx = -10_000
    fitted = False
    for idx, as_of in enumerate(dates):
        history = spy_prices.filter(pl.col("date") <= as_of)
        if history.height < 75:
            rows.append({"date": as_of, "exposure_throttle": 1.0, "regime": "NORMAL"})
            continue
        if (not fitted) or (idx - last_fit_idx) >= refit_every:
            model.fit(history, as_of_date=as_of)
            fitted = True
            last_fit_idx = idx
        pred = model.predict(history, as_of_date=as_of)
        day = pred.filter(pl.col("date") == as_of)
        if day.is_empty():
            rows.append({"date": as_of, "exposure_throttle": 1.0, "regime": "NORMAL"})
        else:
            row = day.row(0, named=True)
            rows.append(
                {
                    "date": as_of,
                    "exposure_throttle": float(row["exposure_throttle"]),
                    "regime": str(row["regime"]),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))


def _historical_nlp_panel(store: PITStore, preds: pl.DataFrame) -> pl.DataFrame:
    """Score the lake EVENTS table into a historical PIT NLP panel."""
    if not store.has_table(TABLE_EVENTS):
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.String, "score": pl.Float64})
    events = store.read_raw_table(TABLE_EVENTS)
    if events.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.String, "score": pl.Float64})
    extractor = Filing8KExtractor(
        model_cutoff_date=date(2012, 12, 31),
        model_id="cupel_lexicon_e2e",
    )
    filings = [
        {
            "permaticker": int(row["permaticker"]),
            "ticker": str(row["ticker"]),
            "text": str(row["event_text"]),
            "filing_time": row["event_time"],
        }
        for row in events.iter_rows(named=True)
    ]
    scored = extractor.extract_batch(filings)
    frames: list[pl.DataFrame] = []
    for as_of in preds["date"].unique().sort().to_list():
        feat = build_pit_nlp_features(scored, as_of_date=as_of)
        if not feat.is_empty():
            frames.append(feat.select(["date", "ticker", "score"]))
    if not frames:
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.String, "score": pl.Float64})
    return pl.concat(frames, how="vertical")


def _backtest_expected_slippage(
    fills: list[Any],
    prices: pl.DataFrame,
    as_of: date,
) -> dict[str, float]:
    """Expected slippage from the Phase 1 cost model, independent of the paper broker."""
    px_col = "closeadj" if "closeadj" in prices.columns else "close"
    expected: dict[str, float] = {}
    for fill in fills:
        if fill.status != "filled" or fill.quantity <= 0.0:
            continue
        hist = prices.filter(
            (pl.col("ticker") == fill.ticker) & (pl.col("date") <= as_of)
        ).sort("date")
        if hist.height < 2:
            expected[fill.ticker] = 0.0
            continue
        tail = hist.tail(21)
        closes = tail[px_col].to_numpy()
        vols = (
            tail["volume"].to_numpy()
            if "volume" in tail.columns
            else np.full(len(closes), 1_000_000.0)
        )
        rets = np.diff(closes) / np.maximum(closes[:-1], 1e-9)
        daily_vol = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.015
        adv_dollar = float(np.mean(closes * vols))
        expected[fill.ticker] = expected_backtest_slippage_bps(
            quantity=float(fill.quantity),
            price=float(fill.fill_price),
            adv_dollar=adv_dollar,
            daily_vol=daily_vol,
        )
    return expected


def run_e2e_pipeline(
    settings: CupelSettings,
    *,
    seed: int = 42,
    n_equities: int = 40,
    start_year: int = 2020,
    end_year: int = 2025,
    forward_horizon: int = 5,
    min_train_days: int = 252,
    step_days: int = 126,
    n_estimators: int = 50,
    rebalance_every: int = 5,
    regenerate: bool = False,
    vault_start_date: date | None = date(2024, 1, 1),
) -> dict[str, Any]:
    """Execute the full offline Cupel Phases 0-4 pipeline and write portal-readable artifacts."""
    settings.ensure_dirs()
    store = PITStore(settings.data_dir)
    manifest = store.load_manifest()
    if regenerate or not manifest.tables:
        store = generate_synthetic_pit_lake(
            settings.data_dir,
            seed=seed,
            n_equities=n_equities,
            start_year=start_year,
            end_year=end_year,
        )

    # ------------------------------------------------------------------
    # Phase 0: Hard Gate 0 (SHA-256 Manifests + Pandera Bitemporal QA)
    # ------------------------------------------------------------------
    manifest_res = store.verify_manifests()
    qa_res = run_pit_qa(store)
    if not (manifest_res.passed and qa_res.passed):
        raise RuntimeError(
            f"Hard Gate 0 failed: manifests={manifest_res.details}; qa={qa_res.details}"
        )

    raw_prices = store.read_raw_table(TABLE_PRICES)
    start_date = raw_prices["date"].min()
    end_date = raw_prices["date"].max()
    assert isinstance(start_date, date) and isinstance(end_date, date)

    panel = store.build_pit_panel(
        start_date,
        end_date,
        as_of_date=end_date,
        sp500_only=True,
        include_etfs=False,
    )
    all_prices = store.get_prices(end_date, start_date=start_date)
    spy_prices = (
        all_prices.filter(pl.col("ticker") == HEDGE_TICKER)
        if "ticker" in all_prices.columns
        else None
    )
    if spy_prices is not None and spy_prices.is_empty():
        spy_prices = None

    # ------------------------------------------------------------------
    # Phase 1: Cross-Sectional Features -> Walk-Forward GBDT -> Backtest & Gate 1
    # ------------------------------------------------------------------
    features = build_cross_sectional_features(panel, forward_horizon=forward_horizon)
    unique_dates = features["date"].unique().sort().to_list()
    eff_min_train = min(min_train_days, max(60, len(unique_dates) // 2))
    eff_step = min(step_days, max(21, (len(unique_dates) - eff_min_train) // 3))

    ensemble = WalkForwardGBDTEnsemble(
        model_id="gbdt_ensemble_e2e",
        forward_horizon=forward_horizon,
        params=GBDTHyperparameters(n_estimators=n_estimators, random_state=seed),
    )
    preds = ensemble.fit_predict_walk_forward(
        features,
        min_train_days=eff_min_train,
        step_days=eff_step,
        vault_start_date=vault_start_date,
        include_vault=False,
    )

    top_k = min(25, settings.max_positions)
    primary_bt = run_panel_backtest(
        preds,
        panel,
        spy_prices=spy_prices,
        capital_usd=settings.capital_usd,
        top_k=top_k,
        rebalance_every=rebalance_every,
        use_optimizer=True,
        settings=settings,
    )

    ledger = TrialLedger(settings.artifacts_dir / "trial_ledger.sqlite")
    ledger.log_backtest(
        ensemble.model_id,
        primary_bt,
        config={"variant": "ensemble_optimizer", "allocator": "stage1_optimizer"},
        trial_id="e2e_primary_ensemble",
    )
    lgbm_preds = _standardize_pred_column(preds, "lgbm_pred").join(
        preds.select(["date", "permaticker", "ticker", "sector", "vol_20d", "expected_return"]),
        on=["date", "permaticker"],
        how="left",
    )
    xgb_preds = _standardize_pred_column(preds, "xgb_pred").join(
        preds.select(["date", "permaticker", "ticker", "sector", "vol_20d", "expected_return"]),
        on=["date", "permaticker"],
        how="left",
    )
    for variant_name, pred_df, optimized in (
        ("lgbm_only", lgbm_preds, True),
        ("xgb_only", xgb_preds, True),
        ("ensemble_equal_weight_research", preds, False),
    ):
        alt_bt = run_panel_backtest(
            pred_df,
            panel,
            spy_prices=spy_prices,
            capital_usd=settings.capital_usd,
            top_k=top_k,
            rebalance_every=rebalance_every,
            use_optimizer=optimized,
            settings=settings,
        )
        ledger.log_backtest(
            variant_name,
            alt_bt,
            config={
                "variant": variant_name,
                "allocator": "stage1_optimizer" if optimized else "equal_weight",
            },
            trial_id=f"e2e_{variant_name}",
        )

    trial_matrix = ledger.get_returns_matrix()
    n_eff = compute_effective_trials(trial_matrix)
    dsr = compute_deflated_sharpe(primary_bt.daily_returns, n_eff)
    pbo = compute_pbo(trial_matrix)
    factors = build_synthetic_ff5_mom_factors(panel, spy_prices=spy_prices)
    ff5_attr = compute_ff5_mom_attribution(primary_bt.daily_results, factors)

    provisional_summary = ValidationSummary(
        net_sharpe=primary_bt.net_sharpe,
        cagr=primary_bt.cagr,
        max_drawdown=primary_bt.max_drawdown,
        dsr=dsr,
        pbo=pbo,
        n_eff_trials=max(n_eff, 1.0),
        ff5_alpha_tstat=float(ff5_attr["alpha_tstat"]),
        annual_turnover=max(primary_bt.annual_turnover, 0.0),
        gate_passed=False,
    )
    gate1_res = evaluate_hard_gate_1(provisional_summary)
    cpcv_metrics = cpcv_diagnostic(preds, panel, forward_horizon=forward_horizon)
    gate1_res = gate1_res.model_copy(update={"metrics": {**gate1_res.metrics, **cpcv_metrics}})
    validation_summary = provisional_summary.model_copy(update={"gate_passed": gate1_res.passed})
    if vault_start_date is not None:
        vault_preds = ensemble.fit_predict_walk_forward(
            features,
            min_train_days=eff_min_train,
            step_days=eff_step,
            vault_start_date=vault_start_date,
            include_vault=True,
        ).filter(pl.col("date") >= vault_start_date)
        if vault_preds.height > 0:
            vault_bt = run_panel_backtest(
                vault_preds,
                panel,
                spy_prices=spy_prices,
                capital_usd=settings.capital_usd,
                top_k=top_k,
                rebalance_every=rebalance_every,
                use_optimizer=True,
                settings=settings,
            )
            gate1_res = gate1_res.model_copy(
                update={
                    "metrics": {
                        **gate1_res.metrics,
                        "vault_net_sharpe": float(vault_bt.net_sharpe),
                    },
                    "details": (
                        gate1_res.details
                        + f" Vault evaluated once from {vault_start_date.isoformat()}: "
                        + f"net_sharpe={vault_bt.net_sharpe:.3f}."
                    ),
                }
            )

    # ------------------------------------------------------------------
    # Phase 3: NLP 8-K + Temporal Vol Forecaster + Track B Geospatial Blend
    # ------------------------------------------------------------------
    latest_date = preds["date"].max()
    assert isinstance(latest_date, date)

    vol_df: pl.DataFrame | None = None
    latest_vol_regime = "NORMAL"
    latest_vol_throttle = 1.0
    exposure_by_date: dict[date, float] = {}
    if spy_prices is not None and spy_prices.height >= 75:
        vol_df = _expanding_vol_throttle(spy_prices, seed=seed, refit_every=21)
        if not vol_df.is_empty():
            latest_row = vol_df.sort("date").tail(1).row(0, named=True)
            latest_vol_regime = str(latest_row.get("regime", "NORMAL"))
            latest_vol_throttle = float(latest_row["exposure_throttle"])
            exposure_by_date = {
                row["date"]: float(row["exposure_throttle"])
                for row in vol_df.iter_rows(named=True)
            }

    nlp_df = _historical_nlp_panel(store, preds)
    climate_df = generate_synthetic_climate_grid(
        start_year=max(start_date.year, latest_date.year - 2),
        end_year=latest_date.year,
        seed=seed,
    )
    geo_raw = build_geospatial_alpha_signals(climate_df, as_of_date=latest_date)
    geo_df = map_track_b_geo_to_equities(geo_raw, panel)

    blended_preds = blend_orthogonal_signals(
        preds,
        nlp_scores=nlp_df,
        geo_scores=geo_df,
        vol_throttle=vol_df,
    )

    enhanced_bt = run_panel_backtest(
        blended_preds,
        panel,
        spy_prices=spy_prices,
        capital_usd=settings.capital_usd,
        top_k=top_k,
        rebalance_every=rebalance_every,
        use_optimizer=True,
        settings=settings,
        exposure_by_date=exposure_by_date,
    )
    aligned_bt = primary_bt.daily_results.select(
        ["date", pl.col("net_return").alias("base_ret")]
    ).join(
        enhanced_bt.daily_results.select(["date", pl.col("net_return").alias("enh_ret")]),
        on="date",
        how="inner",
    )
    gate3_res = evaluate_hard_gate_3(
        aligned_bt["base_ret"].to_numpy(),
        aligned_bt["enh_ret"].to_numpy(),
    )

    latest_equity_df = blended_preds.filter(pl.col("date") == latest_date)
    latest_equity_signals: list[AlphaPrediction] = WalkForwardGBDTEnsemble.frame_to_signals(
        latest_equity_df
    )
    latest_geo_signals: list[AlphaPrediction] = []
    if not geo_raw.is_empty():
        geo_latest_date = geo_raw["date"].max()
        latest_geo_signals = to_alpha_predictions(
            geo_raw.filter(pl.col("date") == geo_latest_date)
        )
    all_latest_signals = [*latest_equity_signals, *latest_geo_signals]

    # ------------------------------------------------------------------
    # Phase 2: Ledoit-Wolf Optimizer -> RiskSupervisor -> Paper Execution & Gate 2
    # ------------------------------------------------------------------
    returns_wide, spy_ret_arr, live_prices = _build_returns_history(
        panel,
        spy_prices,
        as_of_date=latest_date,
    )
    sector_map = {sig.ticker: sig.sector for sig in latest_equity_signals}

    target_weights = optimize_portfolio(
        latest_equity_signals,
        returns_wide,
        settings=settings,
        spy_returns=spy_ret_arr,
        rebalance_date=latest_date,
    )

    risk_supervisor = RiskSupervisor(
        settings=settings,
        state_path=settings.artifacts_dir / "risk_supervisor_state.sqlite",
        initial_nav=settings.capital_usd,
    )
    broker = PaperBrokerAdapter(
        initial_cash=settings.capital_usd,
        ledger_path=settings.artifacts_dir / "paper_fills.sqlite",
        market_prices=live_prices,
    )
    broker.connect()
    try:
        reconciler = ExecutionReconciler(broker, risk_supervisor)
        rebalance_res = reconciler.rebalance(
            target_weights,
            live_prices,
            sector_map=sector_map,
            start_of_day_nav=settings.capital_usd,
            rebalance_date=latest_date,
        )
    finally:
        broker.disconnect()

    expected_slip_map = _backtest_expected_slippage(rebalance_res.fills, all_prices, latest_date)
    paper_formula_map = {
        fill.ticker: (
            broker.spy_half_spread_bps
            + broker.impact_coeff_bps * math.sqrt(fill.quantity / broker.spy_adv_shares)
            if fill.ticker == HEDGE_TICKER
            else broker.half_spread_bps
            + broker.impact_coeff_bps * math.sqrt(fill.quantity / broker.default_adv_shares)
        )
        for fill in rebalance_res.fills
        if fill.status == "filled"
    }
    if expected_slip_map and paper_formula_map and expected_slip_map == paper_formula_map:
        raise RuntimeError("Hard Gate 2 expected slippage matched the paper broker formula.")

    gate2_res = evaluate_hard_gate_2(
        rebalance_res.fills,
        expected_slippage_bps=expected_slip_map,
    )

    # ------------------------------------------------------------------
    # Phase 4: Persist Portal-Readable Artifacts & Sync Kill-Switch State
    # ------------------------------------------------------------------
    _atomic_write_json(
        settings.artifacts_dir / "gate1_report.json",
        gate1_res.model_dump_json(indent=2),
    )
    _atomic_write_json(
        settings.artifacts_dir / "gate2_report.json",
        gate2_res.model_dump_json(indent=2),
    )
    _atomic_write_json(
        settings.artifacts_dir / "gate3_report.json",
        gate3_res.model_dump_json(indent=2),
    )
    _atomic_write_json(
        settings.artifacts_dir / "signals_latest.json",
        json.dumps(
            {
                "as_of": latest_date.isoformat(),
                "signals": [s.model_dump(mode="json") for s in all_latest_signals],
            },
            indent=2,
        ),
    )
    _atomic_write_json(
        settings.artifacts_dir / "portfolio_target.json",
        json.dumps(
            {
                "as_of": latest_date.isoformat(),
                "weights": [w.model_dump(mode="json") for w in target_weights],
            },
            indent=2,
        ),
    )

    portal_service = CupelPortalService(settings=settings)
    portal_service.set_kill_switch(
        level=risk_supervisor.level.to_schema_literal(),
        reason=risk_supervisor.triggered_reason,
        triggered_by="run-e2e",
        nav_usd=rebalance_res.nav_after,
        drawdown=min(0.0, risk_supervisor.current_drawdown_pct),
    )

    summary_payload: dict[str, Any] = {
        "as_of": latest_date.isoformat(),
        "data_dir": str(settings.data_dir),
        "artifacts_dir": str(settings.artifacts_dir),
        "phase0_passed": True,
        "phase1_net_sharpe": round(validation_summary.net_sharpe, 4),
        "phase1_dsr": round(validation_summary.dsr, 4),
        "phase1_pbo": round(validation_summary.pbo, 4),
        "phase1_gate_passed": validation_summary.gate_passed,
        "phase3_vol_regime": latest_vol_regime,
        "phase3_vol_throttle": latest_vol_throttle,
        "phase3_signals_count": len(all_latest_signals),
        "phase3_gate_passed": gate3_res.passed,
        "phase2_positions": len(target_weights),
        "phase2_fills": len(rebalance_res.fills),
        "phase2_nav_after": round(rebalance_res.nav_after, 2),
        "phase2_gate_passed": gate2_res.passed,
        "artifacts": [
            "gate1_report.json",
            "gate2_report.json",
            "gate3_report.json",
            "signals_latest.json",
            "portfolio_target.json",
            "kill_switch.json",
            "e2e_summary.json",
        ],
    }
    _atomic_write_json(
        settings.artifacts_dir / "e2e_summary.json",
        json.dumps(summary_payload, indent=2),
    )
    return summary_payload


@app.command("init-synthetic")
def init_synthetic(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Target PIT Parquet data directory."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    n_equities: Annotated[
        int,
        typer.Option("--n-equities", min=10, help="Number of synthetic US equities."),
    ] = 60,
    start_year: Annotated[
        int,
        typer.Option("--start-year", help="First calendar year of the synthetic PIT lake."),
    ] = 2013,
    end_year: Annotated[
        int,
        typer.Option("--end-year", help="Final calendar year of the synthetic PIT lake."),
    ] = 2025,
) -> None:
    """Generate the deterministic 12-year synthetic bitemporal PIT Parquet lake."""
    settings = _resolve_settings(data_dir=data_dir)
    store = generate_synthetic_pit_lake(
        settings.data_dir,
        seed=seed,
        n_equities=n_equities,
        start_year=start_year,
        end_year=end_year,
    )
    manifest = store.load_manifest()

    table = Table(title=f"Cupel Synthetic PIT Lake ({settings.data_dir})")
    table.add_column("Table", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("SHA-256 (prefix)", style="magenta")
    for name, entry in sorted(manifest.tables.items()):
        table.add_row(name, f"{entry.row_count:,}", entry.sha256[:12])
    console.print(table)


@app.command("ingest-sharadar")
def ingest_sharadar(
    table: Annotated[str, typer.Option("--table", help="Sharadar table code, e.g. SEP, SFP, SF1.")],
    path: Annotated[Path, typer.Option("--path", help="Local ZIP, CSV, or Parquet fixture.")],
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Target PIT Parquet data directory."),
    ] = None,
    tickers_path: Annotated[
        Path | None,
        typer.Option(
            "--tickers-path",
            help="Optional TICKERS fixture used to resolve permatickers.",
        ),
    ] = None,
) -> None:
    """Ingest a local Sharadar bulk fixture into the PIT lake. Does not call the live API."""
    settings = _resolve_settings(data_dir=data_dir)
    store = PITStore(settings.data_dir)
    ingestor = SharadarIngestor()
    tickers_map = None
    if tickers_path is not None:
        tickers_norm = ingestor.ingest_file("TICKERS", tickers_path, store=store)
        tickers_map = ingestor.build_tickers_map(tickers_norm)
    elif store.has_table("tickers"):
        tickers_map = ingestor.build_tickers_map(store.read_raw_table("tickers"))
    frame = ingestor.ingest_file(table, path, tickers_map=tickers_map, store=store)
    console.print(f"Ingested {frame.height:,} rows from {path} into {settings.data_dir} ({table}).")


@app.command("ingest-alfred")
def ingest_alfred(
    path: Annotated[Path, typer.Option("--path", help="Local ALFRED/FRED JSON fixture.")],
    series: Annotated[str, typer.Option("--series", help="Macro series id, e.g. CPIAUCSL.")],
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Target PIT Parquet data directory."),
    ] = None,
) -> None:
    """Ingest a local ALFRED vintage JSON fixture into the PIT lake. Does not call FRED."""
    settings = _resolve_settings(data_dir=data_dir)
    store = PITStore(settings.data_dir)
    frame = AlfredIngestor().ingest_json_file(path, series, store=store)
    console.print(
        f"Ingested {frame.height:,} vintage rows for {series} into {settings.data_dir}."
    )


@app.command("pit-audit")
def pit_audit(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="PIT Parquet data directory to audit."),
    ] = None,
) -> None:
    """Run Pandera bitemporal QA and SHA-256 manifest verification; exit non-zero on failure."""
    settings = _resolve_settings(data_dir=data_dir)
    store = PITStore(settings.data_dir)
    manifest_res = store.verify_manifests()
    qa_res = run_pit_qa(store)
    passed = manifest_res.passed and qa_res.passed

    table = Table(title=f"Cupel Hard Gate 0 PIT Audit ({settings.data_dir})")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")
    table.add_row(
        "SHA-256 Manifests",
        "[green]PASS[/green]" if manifest_res.passed else "[red]FAIL[/red]",
        manifest_res.details,
    )
    table.add_row(
        "Pandera Bitemporal QA",
        "[green]PASS[/green]" if qa_res.passed else "[red]FAIL[/red]",
        qa_res.details,
    )
    console.print(table)

    if not passed:
        raise typer.Exit(code=1)


@app.command("run-e2e")
def run_e2e(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="PIT Parquet data directory."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Output artifacts directory for portal JSONs."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    n_equities: Annotated[
        int,
        typer.Option("--n-equities", min=20, help="Number of synthetic US equities if generated."),
    ] = 40,
    start_year: Annotated[
        int,
        typer.Option("--start-year", help="First calendar year if synthetic lake is generated."),
    ] = 2020,
    end_year: Annotated[
        int,
        typer.Option("--end-year", help="Final calendar year if synthetic lake is generated."),
    ] = 2025,
    n_estimators: Annotated[
        int,
        typer.Option("--n-estimators", min=10, help="Boosting rounds per walk-forward GBDT fold."),
    ] = 50,
    regenerate: Annotated[
        bool,
        typer.Option("--regenerate", help="Force regenerating the synthetic PIT lake."),
    ] = False,
) -> None:
    """Run full offline Phases 0-4 pipeline and save JSON artifacts readable by the API portal."""
    settings = _resolve_settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    try:
        summary = run_e2e_pipeline(
            settings,
            seed=seed,
            n_equities=n_equities,
            start_year=start_year,
            end_year=end_year,
            n_estimators=n_estimators,
            regenerate=regenerate,
        )
    except Exception as exc:
        console.print(f"[red]E2E pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Cupel End-to-End Pipeline Summary (as_of={summary['as_of']})")
    table.add_column("Phase", style="cyan")
    table.add_column("Outcome")
    table.add_column("Key Metrics")
    table.add_row(
        "Phase 0: PIT Lake",
        "[green]PASS[/green]",
        f"data_dir={summary['data_dir']}",
    )
    table.add_row(
        "Phase 1: GBDT Alpha",
        "[green]PASS[/green]" if summary["phase1_gate_passed"] else "[yellow]RECORDED[/yellow]",
        (
            f"sharpe={summary['phase1_net_sharpe']:.3f}, "
            f"dsr={summary['phase1_dsr']:.3f}, pbo={summary['phase1_pbo']:.3f}"
        ),
    )
    table.add_row(
        "Phase 3: Alt Signals",
        "[green]PASS[/green]" if summary["phase3_gate_passed"] else "[yellow]RECORDED[/yellow]",
        (
            f"vol={summary['phase3_vol_regime']} "
            f"(throttle={summary['phase3_vol_throttle']:.2f}), "
            f"signals={summary['phase3_signals_count']}"
        ),
    )
    table.add_row(
        "Phase 2: Portfolio & Paper OMS",
        "[green]PASS[/green]" if summary["phase2_gate_passed"] else "[red]FAIL[/red]",
        (
            f"weights={summary['phase2_positions']}, "
            f"fills={summary['phase2_fills']}, nav=${summary['phase2_nav_after']:,.2f}"
        ),
    )
    table.add_row(
        "Phase 4: Portal Artifacts",
        "[green]WRITTEN[/green]",
        f"{len(summary['artifacts'])} files in {summary['artifacts_dir']}",
    )
    console.print(table)


@app.command("status")
def status_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="PIT Parquet data directory."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Artifacts directory."),
    ] = None,
) -> None:
    """Display Rich summary tables of PIT tables, manifests, artifacts, and kill-switch state."""
    settings = _resolve_settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    service = CupelPortalService(settings=settings)
    manifest = service.store.load_manifest()
    manifest_res = service.store.verify_manifests()
    ks = service.get_kill_switch_state()

    pit_table = Table(title=f"Cupel PIT Data Lake ({settings.data_dir})")
    pit_table.add_column("Table", style="cyan")
    pit_table.add_column("Rows", justify="right")
    pit_table.add_column("SHA-256")
    if manifest.tables:
        for name, entry in sorted(manifest.tables.items()):
            pit_table.add_row(name, f"{entry.row_count:,}", entry.sha256[:12])
    else:
        pit_table.add_row("(empty)", "0", "-")
    console.print(pit_table)

    artifact_files = (
        sorted(p.name for p in settings.artifacts_dir.iterdir() if p.is_file())
        if settings.artifacts_dir.exists()
        else []
    )
    ops_table = Table(title="Cupel Platform Status")
    ops_table.add_column("Subsystem", style="cyan")
    ops_table.add_column("State")
    ops_table.add_column("Details")
    ops_table.add_row(
        "Manifest Integrity",
        "[green]VALID[/green]" if manifest_res.passed else "[yellow]INVALID[/yellow]",
        manifest_res.details,
    )
    ops_table.add_row(
        "Kill-Switch",
        "[red]ACTIVE[/red]" if ks.active else "[green]CLEAR[/green]",
        f"level={ks.level} nav=${ks.nav_usd:,.2f} dd={ks.drawdown:.2%} reason={ks.reason or '-'}",
    )
    ops_table.add_row(
        "Artifacts",
        str(len(artifact_files)),
        ", ".join(artifact_files) if artifact_files else f"none in {settings.artifacts_dir}",
    )
    console.print(ops_table)


@app.command("serve-api")
def serve_api(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "0.0.0.0",
    port: Annotated[
        int | None,
        typer.Option("--port", help="Bind TCP port (defaults to $PORT or 8000)."),
    ] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override CUPEL_DATA_DIR for the API server."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override CUPEL_ARTIFACTS_DIR for the API server."),
    ] = None,
) -> None:
    """Launch the Uvicorn ASGI server serving cupel.api.app:create_app."""
    if data_dir is not None:
        os.environ["CUPEL_DATA_DIR"] = str(data_dir)
    if artifacts_dir is not None:
        os.environ["CUPEL_ARTIFACTS_DIR"] = str(artifacts_dir)
    resolved_port = port if port is not None else int(os.getenv("PORT", "8000"))
    uvicorn.run(
        "cupel.api.app:create_app",
        host=host,
        port=resolved_port,
        reload=reload,
        factory=True,
    )


if __name__ == "__main__":
    app()

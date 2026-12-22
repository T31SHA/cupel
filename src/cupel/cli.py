"""Project Cupel command-line interface built with Typer and Rich."""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta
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
from cupel.data import MARKET_TZ, PITStore, generate_synthetic_pit_lake, run_pit_qa
from cupel.execution import ExecutionReconciler, PaperBrokerAdapter, evaluate_hard_gate_2
from cupel.features import build_cross_sectional_features
from cupel.models import GBDTHyperparameters, WalkForwardGBDTEnsemble
from cupel.portfolio import RiskSupervisor, optimize_portfolio
from cupel.schemas import (
    HEDGE_TICKER,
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
    )

    top_k = min(25, settings.max_positions)
    primary_bt = run_panel_backtest(
        preds,
        panel,
        spy_prices=spy_prices,
        capital_usd=settings.capital_usd,
        top_k=top_k,
        rebalance_every=rebalance_every,
    )

    ledger = TrialLedger(settings.artifacts_dir / "trial_ledger.sqlite")
    ledger.log_backtest(
        ensemble.model_id,
        primary_bt,
        config={"variant": "ensemble", "top_k": top_k, "rebalance_every": rebalance_every},
        trial_id="e2e_primary_ensemble",
    )
    for variant_name, pred_df, k_val, reb_val in (
        ("lgbm_only", _standardize_pred_column(preds, "lgbm_pred"), top_k, rebalance_every),
        ("xgb_only", _standardize_pred_column(preds, "xgb_pred"), top_k, rebalance_every),
        ("ensemble_conc", preds, max(settings.min_positions, top_k - 5), rebalance_every),
        ("ensemble_biweekly", preds, top_k, max(rebalance_every * 2, 10)),
    ):
        alt_bt = run_panel_backtest(
            pred_df,
            panel,
            spy_prices=spy_prices,
            capital_usd=settings.capital_usd,
            top_k=k_val,
            rebalance_every=reb_val,
        )
        ledger.log_backtest(
            variant_name,
            alt_bt,
            config={"variant": variant_name, "top_k": k_val, "rebalance_every": reb_val},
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
    validation_summary = provisional_summary.model_copy(update={"gate_passed": gate1_res.passed})

    # ------------------------------------------------------------------
    # Phase 3: NLP 8-K + Temporal Vol Forecaster + Track B Geospatial Blend
    # ------------------------------------------------------------------
    latest_date = preds["date"].max()
    assert isinstance(latest_date, date)

    vol_df: pl.DataFrame | None = None
    latest_vol_regime = "NORMAL"
    latest_vol_throttle = 1.0
    if spy_prices is not None and spy_prices.height >= 75:
        vol_model = TemporalVolForecaster(backend="har_quantile", random_state=seed)
        vol_model.fit(spy_prices, as_of_date=latest_date)
        vol_df = vol_model.predict(spy_prices, as_of_date=latest_date)
        vol_latest = vol_model.predict_latest(spy_prices, as_of_date=latest_date)
        latest_vol_regime = vol_latest.regime
        latest_vol_throttle = vol_latest.exposure_throttle

    latest_preds_raw = preds.filter(pl.col("date") == latest_date).sort("score", descending=True)
    top_rows = latest_preds_raw.head(6).to_dicts()
    filing_day = latest_date - timedelta(days=3)
    extractor = Filing8KExtractor(
        model_cutoff_date=date(2019, 12, 31),
        model_id="cupel_lexicon_e2e",
    )
    sample_filings = [
        {
            "permaticker": int(row["permaticker"]),
            "ticker": str(row["ticker"]),
            "text": (
                "Item 2.02: Strong quarterly revenue growth beat consensus and raised guidance."
                if idx % 2 == 0
                else "Item 8.01: Company reaffirmed full-year margin outlook with steady demand."
            ),
            "filing_time": datetime(
                filing_day.year, filing_day.month, filing_day.day, 16, 30, tzinfo=MARKET_TZ
            ),
        }
        for idx, row in enumerate(top_rows)
    ]
    events_df = extractor.extract_batch(sample_filings)
    nlp_df = build_pit_nlp_features(events_df, as_of_date=latest_date)

    climate_df = generate_synthetic_climate_grid(
        start_year=max(start_date.year, latest_date.year - 2),
        end_year=latest_date.year,
        seed=seed,
    )
    geo_df = build_geospatial_alpha_signals(climate_df, as_of_date=latest_date)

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
    if not geo_df.is_empty():
        geo_latest_date = geo_df["date"].max()
        latest_geo_signals = to_alpha_predictions(geo_df.filter(pl.col("date") == geo_latest_date))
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
            rebalance_date=latest_date,
        )
    finally:
        broker.disconnect()

    expected_slip_map: dict[str, float] = {}
    for fill in rebalance_res.fills:
        if fill.ticker == HEDGE_TICKER:
            half_spread = broker.spy_half_spread_bps
            adv = broker.spy_adv_shares
        else:
            half_spread = broker.half_spread_bps
            adv = broker.default_adv_shares
        expected_slip_map[fill.ticker] = half_spread + broker.impact_coeff_bps * math.sqrt(
            fill.quantity / adv
        )

    gate2_res = evaluate_hard_gate_2(
        rebalance_res.fills,
        expected_slippage_bps=expected_slip_map,
    )

    # ------------------------------------------------------------------
    # Phase 4: Persist Portal-Readable Artifacts & Sync Kill-Switch State
    # ------------------------------------------------------------------
    _atomic_write_json(
        settings.artifacts_dir / "gate1_report.json",
        validation_summary.model_dump_json(indent=2),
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

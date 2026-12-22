"""End-to-End Cross-Phase Integration Suite (Phases 0 -> 1 -> 3 -> 2 -> 4)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cupel.api import create_app
from cupel.cli import app as cli_app
from cupel.config import CupelSettings
from cupel.data import (
    MARKET_TZ,
    generate_synthetic_pit_lake,
    run_pit_qa,
)
from cupel.execution import (
    ExecutionReconciler,
    PaperBrokerAdapter,
    evaluate_hard_gate_2,
)
from cupel.features import build_cross_sectional_features
from cupel.models import GBDTHyperparameters, WalkForwardGBDTEnsemble
from cupel.portfolio import RiskSupervisor, optimize_portfolio
from cupel.schemas import HEDGE_TICKER, TABLE_PRICES, ValidationSummary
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
    CombinatorialPurgedCV,
    TrialLedger,
    build_synthetic_ff5_mom_factors,
    compute_deflated_sharpe,
    compute_effective_trials,
    compute_ff5_mom_attribution,
    compute_pbo,
    evaluate_hard_gate_1,
    run_panel_backtest,
)


def test_full_cross_phase_e2e_pipeline(tmp_path: Path) -> None:
    """Verify seamless end-to-end interoperability across Phases 0, 1, 3, 2, and 4."""
    data_dir = tmp_path / "pit_lake"
    artifacts_dir = tmp_path / "artifacts"
    settings = CupelSettings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    settings.ensure_dirs()

    # ------------------------------------------------------------------
    # Phase 0: Synthetic Bitemporal PIT Lake + Hard Gate 0
    # ------------------------------------------------------------------
    store = generate_synthetic_pit_lake(
        data_dir,
        seed=42,
        n_equities=36,
        start_year=2020,
        end_year=2025,
    )
    manifest_res = store.verify_manifests()
    qa_res = run_pit_qa(store)
    assert manifest_res.passed, manifest_res.details
    assert qa_res.passed, qa_res.details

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
    spy_prices = all_prices.filter(pl.col("ticker") == HEDGE_TICKER)
    assert not panel.is_empty()
    assert not spy_prices.is_empty()

    # ------------------------------------------------------------------
    # Phase 1: Features -> WalkForwardGBDTEnsemble -> Panel Backtest -> CPCV/PBO/DSR/FF5
    # ------------------------------------------------------------------
    features = build_cross_sectional_features(panel, forward_horizon=5)
    assert not features.is_empty()

    ensemble = WalkForwardGBDTEnsemble(
        model_id="gbdt_e2e_test",
        forward_horizon=5,
        params=GBDTHyperparameters(n_estimators=40, random_state=42),
    )
    preds = ensemble.fit_predict_walk_forward(
        features,
        min_train_days=252,
        step_days=126,
    )
    assert not preds.is_empty()

    primary_bt = run_panel_backtest(
        preds,
        panel,
        spy_prices=spy_prices,
        capital_usd=settings.capital_usd,
        top_k=25,
        rebalance_every=5,
        use_optimizer=True,
        settings=settings,
    )
    assert len(primary_bt.daily_returns) > 100
    assert math.isfinite(primary_bt.net_sharpe)

    # Verify CPCV splitter yields non-overlapping purged train/test splits on feature dates
    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, purge_days=6, embargo_days=21)
    cpcv_splits = list(cpcv.split(features["date"].unique().sort().to_list()))
    assert len(cpcv_splits) == 15
    for tr_idx, te_idx in cpcv_splits:
        assert set(tr_idx.tolist()).isdisjoint(set(te_idx.tolist()))

    ledger = TrialLedger(artifacts_dir / "trial_ledger.sqlite")
    ledger.log_backtest("gbdt_ensemble", primary_bt, trial_id="t0")
    for idx, k_alt in enumerate((18, 22, 30), start=1):
        alt_bt = run_panel_backtest(
            preds,
            panel,
            spy_prices=spy_prices,
            capital_usd=settings.capital_usd,
            top_k=k_alt,
            rebalance_every=5 + idx,
        )
        ledger.log_backtest(f"variant_{k_alt}", alt_bt, trial_id=f"t{idx}")

    trial_mat = ledger.get_returns_matrix()
    n_eff = compute_effective_trials(trial_mat)
    dsr = compute_deflated_sharpe(primary_bt.daily_returns, n_eff)
    pbo = compute_pbo(trial_mat)
    factors = build_synthetic_ff5_mom_factors(panel, spy_prices=spy_prices)
    ff5 = compute_ff5_mom_attribution(primary_bt.daily_results, factors)

    assert n_eff >= 1.0
    assert 0.0 <= dsr <= 1.0
    assert 0.0 <= pbo <= 1.0
    assert math.isfinite(ff5["alpha_tstat"])

    val_summary = ValidationSummary(
        net_sharpe=primary_bt.net_sharpe,
        cagr=primary_bt.cagr,
        max_drawdown=primary_bt.max_drawdown,
        dsr=dsr,
        pbo=pbo,
        n_eff_trials=n_eff,
        ff5_alpha_tstat=float(ff5["alpha_tstat"]),
        annual_turnover=max(primary_bt.annual_turnover, 0.0),
        gate_passed=False,
    )
    gate1 = evaluate_hard_gate_1(val_summary)
    val_summary = val_summary.model_copy(update={"gate_passed": gate1.passed})
    assert gate1.thresholds["min_sharpe"] == 1.0
    assert gate1.thresholds["min_dsr"] == 0.95
    assert gate1.thresholds["max_pbo"] == 0.10
    assert gate1.thresholds["min_ff5_tstat"] == 2.5
    assert gate1.passed is False

    # ------------------------------------------------------------------
    # Phase 3: NLP 8-K + TemporalVolForecaster + Track B Geospatial + Orthogonal Blend
    # ------------------------------------------------------------------
    latest_date = preds["date"].max()
    assert isinstance(latest_date, date)

    vol_forecaster = TemporalVolForecaster(backend="har_quantile", random_state=42)
    vol_forecaster.fit(spy_prices, as_of_date=latest_date)
    vol_df = vol_forecaster.predict(spy_prices, as_of_date=latest_date)
    latest_vol = vol_forecaster.predict_latest(spy_prices, as_of_date=latest_date)
    assert latest_vol.regime in ("LOW_VOL", "NORMAL", "STRESS")
    assert 0.0 < latest_vol.exposure_throttle <= 1.0

    latest_rows = (
        preds.filter(pl.col("date") == latest_date)
        .sort("score", descending=True)
        .head(5)
        .to_dicts()
    )
    filing_day = latest_date - timedelta(days=3)
    extractor = Filing8KExtractor(
        model_cutoff_date=date(2019, 12, 31),
        model_id="cupel_lexicon_e2e_test",
    )
    events_df = extractor.extract_batch(
        [
            {
                "permaticker": int(r["permaticker"]),
                "ticker": str(r["ticker"]),
                "text": "Item 2.02: Revenue beat consensus and management raised guidance.",
                "filing_time": datetime(
                    filing_day.year, filing_day.month, filing_day.day, 16, 30, tzinfo=MARKET_TZ
                ),
            }
            for r in latest_rows
        ]
    )
    nlp_df = build_pit_nlp_features(events_df, as_of_date=latest_date)
    assert not nlp_df.is_empty()

    climate_df = generate_synthetic_climate_grid(
        start_year=latest_date.year - 2,
        end_year=latest_date.year,
        seed=42,
    )
    geo_raw = build_geospatial_alpha_signals(climate_df, as_of_date=latest_date)
    assert not geo_raw.is_empty()
    geo_df = map_track_b_geo_to_equities(geo_raw, panel)
    assert not geo_df.is_empty()
    assert set(geo_df["ticker"].to_list()).isdisjoint({"EZA", "AFK", "GLD", "DBC", "DBA", "EWZ"})
    geo_latest_date = geo_raw["date"].max()
    geo_predictions = to_alpha_predictions(geo_raw.filter(pl.col("date") == geo_latest_date))
    assert len(geo_predictions) > 0

    blended_df = blend_orthogonal_signals(
        preds,
        nlp_scores=nlp_df,
        geo_scores=geo_df,
        vol_throttle=vol_df,
    )
    assert "blended_score" in blended_df.columns
    assert blended_df.height == preds.height
    latest_base_rank = (
        preds.filter(pl.col("date") == latest_date)
        .sort("score", descending=True)["ticker"]
        .to_list()
    )
    latest_blend_rank = (
        blended_df.filter(pl.col("date") == latest_date)
        .sort("blended_score", descending=True)["ticker"]
        .to_list()
    )
    assert latest_base_rank != latest_blend_rank

    exposure_by_date = {
        row["date"]: float(row["exposure_throttle"]) for row in vol_df.iter_rows(named=True)
    }
    enh_bt = run_panel_backtest(
        blended_df,
        panel,
        spy_prices=spy_prices,
        capital_usd=settings.capital_usd,
        top_k=25,
        rebalance_every=5,
        use_optimizer=True,
        settings=settings,
        exposure_by_date=exposure_by_date,
    )
    aligned = primary_bt.daily_results.select(
        ["date", pl.col("net_return").alias("base_ret")]
    ).join(
        enh_bt.daily_results.select(["date", pl.col("net_return").alias("enh_ret")]),
        on="date",
        how="inner",
    )
    gate3 = evaluate_hard_gate_3(aligned["base_ret"].to_numpy(), aligned["enh_ret"].to_numpy())
    assert gate3.gate_name == "hard_gate_3"
    assert gate3.thresholds["min_sharpe_lift"] == 0.15
    assert gate3.thresholds["min_maxdd_reduction_pct"] == 0.15
    assert gate3.passed is False

    # ------------------------------------------------------------------
    # Phase 2: Ledoit-Wolf Optimizer -> RiskSupervisor -> ExecutionReconciler -> Gate 2
    # ------------------------------------------------------------------
    latest_equity_signals = WalkForwardGBDTEnsemble.frame_to_signals(
        blended_df.filter(pl.col("date") == latest_date)
    )
    assert len(latest_equity_signals) >= settings.min_positions

    eq_hist = (
        panel.filter(pl.col("date") <= latest_date)
        .select(["date", "ticker", "close", "closeadj"])
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("closeadj").pct_change().over("ticker").fill_null(0.0).alias("ret")
        )
    )
    wide_ret = (
        eq_hist.select(["date", "ticker", "ret"])
        .pivot(on="ticker", index="date", values="ret", aggregate_function="last")
        .sort("date")
        .tail(252)
    )
    spy_hist = (
        spy_prices.filter(pl.col("date") <= latest_date)
        .select(["date", "close", "closeadj"])
        .sort("date")
        .with_columns(pl.col("closeadj").pct_change().fill_null(0.0).alias(HEDGE_TICKER))
    )
    wide_ret = wide_ret.join(
        spy_hist.select(["date", HEDGE_TICKER]), on="date", how="left"
    ).with_columns(pl.col(HEDGE_TICKER).fill_null(0.0))
    spy_ret_arr = wide_ret[HEDGE_TICKER].to_numpy().astype(np.float64, copy=False)

    live_prices = {
        str(r["ticker"]): float(r["close"])
        for r in eq_hist.group_by("ticker")
        .agg(pl.col("close").last().alias("close"))
        .iter_rows(named=True)
    }
    live_prices[HEDGE_TICKER] = float(spy_hist["close"][-1])
    sector_map = {sig.ticker: sig.sector for sig in latest_equity_signals}

    target_weights = optimize_portfolio(
        latest_equity_signals,
        wide_ret,
        settings=settings,
        spy_returns=spy_ret_arr,
        rebalance_date=latest_date,
    )
    eq_weights = [w for w in target_weights if not w.is_hedge]
    hedge_weights = [w for w in target_weights if w.is_hedge]
    assert settings.min_positions <= len(eq_weights) <= settings.max_positions
    assert len(hedge_weights) == 1 and hedge_weights[0].ticker == HEDGE_TICKER
    assert max(w.target_weight for w in eq_weights) <= settings.max_single_weight + 1e-6
    assert sum(abs(w.target_weight) for w in target_weights) <= settings.max_gross_leverage + 1e-6

    risk_supervisor = RiskSupervisor(
        settings=settings,
        state_path=artifacts_dir / "risk_supervisor_state.sqlite",
        initial_nav=settings.capital_usd,
    )
    broker = PaperBrokerAdapter(
        initial_cash=settings.capital_usd,
        ledger_path=artifacts_dir / "paper_fills.sqlite",
        market_prices=live_prices,
    )
    broker.connect()
    reconciler = ExecutionReconciler(broker, risk_supervisor)
    rebalance_res = reconciler.rebalance(
        target_weights,
        live_prices,
        sector_map=sector_map,
        rebalance_date=latest_date,
    )
    broker.disconnect()

    assert rebalance_res.risk_check.approved is True
    assert len(rebalance_res.fills) >= settings.min_positions

    from cupel.cli import _backtest_expected_slippage

    expected_slip_map = _backtest_expected_slippage(
        rebalance_res.fills,
        store.get_prices(latest_date),
        latest_date,
    )
    paper_replay = {
        f.ticker: (
            broker.spy_half_spread_bps
            + broker.impact_coeff_bps * math.sqrt(f.quantity / broker.spy_adv_shares)
            if f.ticker == HEDGE_TICKER
            else broker.half_spread_bps
            + broker.impact_coeff_bps * math.sqrt(f.quantity / broker.default_adv_shares)
        )
        for f in rebalance_res.fills
    }
    assert expected_slip_map != paper_replay
    gate2 = evaluate_hard_gate_2(rebalance_res.fills, expected_slippage_bps=expected_slip_map)
    assert gate2.gate_name == "hard_gate_2_slippage_parity"
    assert gate2.passed in (True, False)

    # ------------------------------------------------------------------
    # Phase 4: Persist Artifacts & Verify FastAPI Portal Endpoints
    # ------------------------------------------------------------------
    (artifacts_dir / "gate1_report.json").write_text(
        val_summary.model_dump_json(indent=2), encoding="utf-8"
    )
    (artifacts_dir / "gate2_report.json").write_text(
        gate2.model_dump_json(indent=2), encoding="utf-8"
    )
    (artifacts_dir / "gate3_report.json").write_text(
        gate3.model_dump_json(indent=2), encoding="utf-8"
    )
    all_signals = [*latest_equity_signals, *geo_predictions]
    (artifacts_dir / "signals_latest.json").write_text(
        json.dumps(
            {
                "as_of": latest_date.isoformat(),
                "signals": [s.model_dump(mode="json") for s in all_signals],
            }
        ),
        encoding="utf-8",
    )
    (artifacts_dir / "portfolio_target.json").write_text(
        json.dumps(
            {
                "as_of": latest_date.isoformat(),
                "weights": [w.model_dump(mode="json") for w in target_weights],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(create_app(settings=settings))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["manifest_integrity"]["passed"] is True

    audit_resp = client.post("/v1/pit/audit")
    assert audit_resp.status_code == 200
    assert audit_resp.json()["passed"] is True

    gates_resp = client.get("/v1/gates/summary")
    assert gates_resp.status_code == 200
    gates_body = gates_resp.json()["gates"]
    assert gates_body["gate_0"]["status"] == "PASS"
    assert gates_body["gate_1"]["status"] in ("PASS", "FAIL")
    assert gates_body["gate_2"]["status"] in ("PASS", "FAIL")
    assert gates_body["gate_3"]["status"] in ("PASS", "FAIL")
    assert gates_body["gate_4"]["status"] == "PASS"

    sig_resp = client.get("/v1/signals/latest")
    assert sig_resp.status_code == 200
    sig_body = sig_resp.json()
    assert sig_body["available"] is True
    assert sig_body["count"] == len(all_signals)
    assert sig_body["as_of"] == latest_date.isoformat()

    port_resp = client.get("/v1/portfolio/target")
    assert port_resp.status_code == 200
    port_body = port_resp.json()
    assert port_body["available"] is True
    assert port_body["count"] == len(target_weights)
    assert 0.0 < port_body["gross_exposure"] <= settings.max_gross_leverage + 1e-5

    risk_resp = client.get("/v1/risk/status")
    assert risk_resp.status_code == 200
    assert risk_resp.json()["kill_switch"]["active"] is False

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "cupel_api_requests_total" in metrics_resp.text


def test_cli_run_e2e_populates_portal_artifacts(tmp_path: Path) -> None:
    """Verify `cupel run-e2e` runs offline end-to-end and feeds Phase 4 FastAPI endpoints."""
    runner = CliRunner()
    data_dir = tmp_path / "cli_e2e_pit"
    artifacts_dir = tmp_path / "cli_e2e_artifacts"

    res = runner.invoke(
        cli_app,
        [
            "run-e2e",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--n-equities",
            "32",
            "--start-year",
            "2021",
            "--end-year",
            "2025",
            "--n-estimators",
            "30",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Phase 0: PIT Lake" in res.output
    assert "Phase 4: Portal Artifacts" in res.output

    for filename in (
        "gate1_report.json",
        "gate2_report.json",
        "gate3_report.json",
        "signals_latest.json",
        "portfolio_target.json",
        "kill_switch.json",
        "e2e_summary.json",
    ):
        assert (artifacts_dir / filename).is_file(), f"Missing artifact: {filename}"

    settings = CupelSettings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    client = TestClient(create_app(settings=settings))

    assert client.get("/health").status_code == 200
    assert client.post("/v1/pit/audit").json()["passed"] is True

    gates = client.get("/v1/gates/summary").json()["gates"]
    assert gates["gate_0"]["status"] == "PASS"
    assert gates["gate_1"]["status"] == "FAIL"
    assert gates["gate_2"]["status"] in ("PASS", "FAIL")
    assert gates["gate_3"]["status"] == "FAIL"
    assert gates["gate_4"]["status"] == "PASS"
    gate1 = json.loads((artifacts_dir / "gate1_report.json").read_text(encoding="utf-8"))
    assert gate1["thresholds"]["min_sharpe"] == 1.0
    assert gate1["thresholds"]["min_dsr"] == 0.95
    assert gate1["thresholds"]["max_pbo"] == 0.10
    assert gate1["thresholds"]["min_ff5_tstat"] == 2.5

    signals = client.get("/v1/signals/latest").json()
    assert signals["available"] is True
    assert signals["count"] >= settings.min_positions

    portfolio = client.get("/v1/portfolio/target").json()
    assert portfolio["available"] is True
    assert portfolio["count"] >= settings.min_positions + 1
    assert portfolio["gross_exposure"] <= settings.max_gross_leverage + 1e-5

    risk = client.get("/v1/risk/status").json()
    assert risk["kill_switch"]["active"] is False
    assert risk["kill_switch"]["triggered_by"] == "run-e2e"
    assert risk["kill_switch"]["nav_usd"] == pytest.approx(
        json.loads((artifacts_dir / "e2e_summary.json").read_text(encoding="utf-8"))[
            "phase2_nav_after"
        ],
        rel=1e-3,
    )

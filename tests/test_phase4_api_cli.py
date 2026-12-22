"""Phase 4 Test Suite: FastAPI B2B Portal, Drift Telemetry, Prometheus Metrics, Dashboard & CLI."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cupel.api import (
    compute_ks_drift,
    compute_psi,
    compute_rolling_ic,
    create_app,
    evaluate_drift_health,
)
from cupel.cli import app as cli_app
from cupel.config import CupelSettings
from cupel.data import PITStore, generate_synthetic_pit_lake
from cupel.schemas import (
    TABLE_PRICES,
    AlphaPrediction,
    GateCheckResult,
    PortfolioWeight,
    ValidationSummary,
)


@pytest.fixture(scope="module")
def shared_synthetic_lake(tmp_path_factory: pytest.TempPathFactory) -> Path:
    lake_dir = tmp_path_factory.mktemp("phase4_pit_lake")
    generate_synthetic_pit_lake(
        lake_dir,
        seed=42,
        n_equities=30,
        start_year=2020,
        end_year=2024,
    )
    return lake_dir


def _clone_lake(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            (dst / item.name).write_bytes(item.read_bytes())
    return dst


def _make_client(data_dir: Path, artifacts_dir: Path) -> TestClient:
    settings = CupelSettings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    app = create_app(settings=settings)
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Drift & Alpha Decay Unit Tests
# ---------------------------------------------------------------------------


def test_compute_psi_identical_and_shifted() -> None:
    rng = np.random.default_rng(123)
    expected = rng.normal(0.0, 1.0, size=2000)

    psi_identical = compute_psi(expected, expected.copy(), bins=10)
    assert psi_identical == pytest.approx(0.0, abs=1e-9)

    actual_same = rng.normal(0.0, 1.0, size=2000)
    psi_same = compute_psi(expected, actual_same, bins=10)
    assert psi_same < 0.05

    actual_shifted = rng.normal(2.0, 1.0, size=2000)
    psi_shifted = compute_psi(expected, actual_shifted, bins=10)
    assert psi_shifted > 0.25


def test_compute_ks_drift_pvalue_and_detection() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(1.5, 1.2, size=1000)

    ks_same = compute_ks_drift(base, same, alpha=0.01)
    assert ks_same["p_value"] > 0.01
    assert ks_same["drift_detected"] is False

    ks_shifted = compute_ks_drift(base, shifted, alpha=0.01)
    assert ks_shifted["p_value"] < 1e-5
    assert ks_shifted["statistic"] > 0.3
    assert ks_shifted["drift_detected"] is True


def test_compute_rolling_ic_healthy_and_decay_alert() -> None:
    rng = np.random.default_rng(99)
    n = 120
    sig = rng.normal(0.0, 1.0, size=n)

    # Strong positive signal throughout
    healthy_ret = 0.6 * sig + 0.4 * rng.normal(0.0, 1.0, size=n)
    healthy = compute_rolling_ic(sig, healthy_ret, window=60, decay_threshold=0.02)
    assert healthy["latest_ic"] > 0.4
    assert healthy["decay_alert"] is False
    assert healthy["observations"] == n

    # Decayed signal in last 60 days (inverted relationship)
    decayed_ret = np.concatenate(
        [
            0.6 * sig[:60] + 0.3 * rng.normal(0.0, 1.0, size=60),
            -0.5 * sig[60:] + 0.3 * rng.normal(0.0, 1.0, size=60),
        ]
    )
    decayed = compute_rolling_ic(sig, decayed_ret, window=60, decay_threshold=0.02)
    assert decayed["latest_ic"] < 0.0
    assert decayed["decay_alert"] is True


def test_evaluate_drift_health_status_levels() -> None:
    rng = np.random.default_rng(21)
    expected = rng.normal(0.0, 1.0, size=1000)
    sig = rng.normal(0.0, 1.0, size=100)
    good_ret = 0.5 * sig + 0.4 * rng.normal(0.0, 1.0, size=100)

    healthy = evaluate_drift_health(expected, expected.copy(), sig, good_ret, window=60)
    assert healthy["status"] == "HEALTHY"
    assert healthy["alert_reasons"] == []
    assert healthy["rolling_ic_60d"] is not None and healthy["rolling_ic_60d"] > 0.2

    # Moderate shift (~0.35 sigma) triggers WARN without crossing 0.25 PSI retrain threshold
    moderate_actual = rng.normal(0.4, 1.0, size=1000)
    warned = evaluate_drift_health(expected, moderate_actual, sig, good_ret, window=60)
    assert warned["status"] in {"WARN", "RETRAIN_REQUIRED"}
    assert len(warned["alert_reasons"]) >= 1

    # Severe shift triggers RETRAIN_REQUIRED
    severe_actual = rng.normal(2.2, 1.0, size=1000)
    bad_ret = -0.6 * sig + 0.2 * rng.normal(0.0, 1.0, size=100)
    retrain = evaluate_drift_health(expected, severe_actual, sig, bad_ret, window=60)
    assert retrain["status"] == "RETRAIN_REQUIRED"
    assert retrain["psi"] > 0.25
    assert any("PSI" in r for r in retrain["alert_reasons"])
    assert any("Rolling 60d IC" in r for r in retrain["alert_reasons"])


# ---------------------------------------------------------------------------
# 2. FastAPI Endpoint & Prometheus Telemetry Tests
# ---------------------------------------------------------------------------


def test_health_and_metrics_endpoints(shared_synthetic_lake: Path, tmp_path: Path) -> None:
    client = _make_client(shared_synthetic_lake, tmp_path / "artifacts")

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["manifest_integrity"]["passed"] is True
    assert body["manifest_integrity"]["tables_checked"] == 7

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text
    for metric_name in (
        "cupel_pit_audit_pass",
        "cupel_portfolio_nav_usd",
        "cupel_portfolio_drawdown",
        "cupel_kill_switch_level",
        "cupel_rolling_ic_60d",
        "cupel_feature_psi_max",
        "cupel_api_requests_total",
    ):
        assert metric_name in text


def test_universe_endpoint_pit_query(shared_synthetic_lake: Path, tmp_path: Path) -> None:
    client = _make_client(shared_synthetic_lake, tmp_path / "artifacts")

    resp = client.get("/v1/universe", params={"as_of": "2022-06-30"})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["as_of"] == "2022-06-30"
    assert payload["count"] > 0
    first = payload["universe"][0]
    assert {"permaticker", "ticker", "name", "sector", "industry", "category"}.issubset(
        first.keys()
    )


def test_pit_audit_endpoint_and_prometheus_gauge(
    shared_synthetic_lake: Path, tmp_path: Path
) -> None:
    lake_copy = _clone_lake(shared_synthetic_lake, tmp_path / "audit_lake")
    client = _make_client(lake_copy, tmp_path / "artifacts")

    resp = client.post("/v1/pit/audit")
    assert resp.status_code == 200
    data = resp.json()
    assert data["passed"] is True
    assert data["manifests"]["passed"] is True
    assert data["qa"]["passed"] is True

    metrics_text = client.get("/metrics").text
    assert "cupel_pit_audit_pass 1.0" in metrics_text

    # Tamper with prices parquet directly on disk -> audit fails & gauge flips to 0.0
    prices_path = PITStore(lake_copy).table_path(TABLE_PRICES)
    raw = pl.read_parquet(prices_path)
    raw.with_columns((pl.col("close") * 1.01).alias("close")).write_parquet(prices_path)

    fail_resp = client.post("/v1/pit/audit")
    assert fail_resp.status_code == 200
    assert fail_resp.json()["passed"] is False
    assert "cupel_pit_audit_pass 0.0" in client.get("/metrics").text


def test_gates_summary_reads_live_pit_and_saved_artifacts(
    shared_synthetic_lake: Path, tmp_path: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Save Phase 1-3 gate reports
    val_summary = ValidationSummary(
        net_sharpe=1.18,
        cagr=0.16,
        max_drawdown=-0.075,
        dsr=0.98,
        pbo=0.06,
        n_eff_trials=10.0,
        ff5_alpha_tstat=2.6,
        annual_turnover=2.4,
        gate_passed=True,
    )
    (artifacts_dir / "gate1_report.json").write_text(
        val_summary.model_dump_json(indent=2), encoding="utf-8"
    )
    (artifacts_dir / "gate2_report.json").write_text(
        GateCheckResult(
            gate_name="gate_2_portfolio",
            passed=True,
            metrics={"max_single_weight": 0.045},
            details="Portfolio constraints verified.",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    (artifacts_dir / "gate3_report.json").write_text(
        GateCheckResult(
            gate_name="gate_3_execution",
            passed=True,
            metrics={"slippage_bps": 4.2},
            details="Paper OMS reconciliation clean.",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    client = _make_client(shared_synthetic_lake, artifacts_dir)
    resp = client.get("/v1/gates/summary")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["overall_ready"] is True
    for g_key in ("gate_0", "gate_1", "gate_2", "gate_3", "gate_4"):
        assert payload["gates"][g_key]["status"] == "PASS"


def test_risk_status_and_kill_switch_persistence(
    shared_synthetic_lake: Path, tmp_path: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    client = _make_client(shared_synthetic_lake, artifacts_dir)

    initial = client.get("/v1/risk/status")
    assert initial.status_code == 200
    assert initial.json()["kill_switch"]["level"] == "none"
    assert initial.json()["kill_switch"]["active"] is False

    trigger = client.post(
        "/v1/risk/kill-switch",
        json={
            "level": "hard",
            "reason": "Drawdown breached -12% limit",
            "triggered_by": "risk-ops",
            "nav_usd": 17500.0,
            "drawdown": -0.125,
        },
    )
    assert trigger.status_code == 200
    ks = trigger.json()["kill_switch"]
    assert ks["level"] == "hard"
    assert ks["active"] is True
    assert ks["nav_usd"] == pytest.approx(17500.0)
    assert ks["drawdown"] == pytest.approx(-0.125)

    # Confirm persisted on disk in artifacts_dir/kill_switch.json
    ks_file = artifacts_dir / "kill_switch.json"
    assert ks_file.is_file()
    persisted = json.loads(ks_file.read_text(encoding="utf-8"))
    assert persisted["level"] == "hard"

    # Confirm Prometheus gauges updated
    metrics_text = client.get("/metrics").text
    assert "cupel_kill_switch_level 2.0" in metrics_text
    assert "cupel_portfolio_nav_usd 17500.0" in metrics_text
    assert "cupel_portfolio_drawdown -0.125" in metrics_text


def test_analytics_drift_endpoint_updates_prometheus(
    shared_synthetic_lake: Path, tmp_path: Path
) -> None:
    client = _make_client(shared_synthetic_lake, tmp_path / "artifacts")
    rng = np.random.default_rng(55)
    expected = rng.normal(0.0, 1.0, size=300).tolist()
    actual = rng.normal(2.5, 1.0, size=300).tolist()
    sig = rng.normal(0.0, 1.0, size=80)
    fwd = (-0.4 * sig + 0.2 * rng.normal(0.0, 1.0, size=80)).tolist()

    resp = client.post(
        "/v1/analytics/drift",
        json={
            "feature_name": "momentum_63d",
            "expected": expected,
            "actual": actual,
            "signal_series": sig.tolist(),
            "forward_returns": fwd,
            "bins": 10,
            "window": 60,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["feature_name"] == "momentum_63d"
    assert body["status"] == "RETRAIN_REQUIRED"
    assert body["psi"] > 0.25
    assert body["rolling_ic"]["decay_alert"] is True

    metrics_text = client.get("/metrics").text
    assert "cupel_feature_psi_max " in metrics_text
    assert "cupel_rolling_ic_60d -" in metrics_text


def test_signals_and_portfolio_target_empty_and_populated(
    shared_synthetic_lake: Path, tmp_path: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    client = _make_client(shared_synthetic_lake, artifacts_dir)

    # Empty state
    sig_empty = client.get("/v1/signals/latest")
    assert sig_empty.status_code == 200
    assert sig_empty.json()["available"] is False
    assert sig_empty.json()["signals"] == []

    port_empty = client.get("/v1/portfolio/target")
    assert port_empty.status_code == 200
    assert port_empty.json()["available"] is False
    assert port_empty.json()["weights"] == []

    # Populate artifacts
    preds = [
        AlphaPrediction(
            date=date(2024, 12, 31),
            permaticker=100001,
            ticker="EQTE01",
            score=1.45,
            expected_return=0.015,
            vol_20d=0.20,
            sector="Technology",
            model_id="lgbm_v1",
        )
    ]
    (artifacts_dir / "signals_latest.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in preds]), encoding="utf-8"
    )
    weights = [
        PortfolioWeight(
            date=date(2024, 12, 31),
            permaticker=100001,
            ticker="EQTE01",
            target_weight=0.045,
            side="long",
            is_hedge=False,
        ),
        PortfolioWeight(
            date=date(2024, 12, 31),
            permaticker=200001,
            ticker="SPY",
            target_weight=-0.10,
            side="short",
            is_hedge=True,
        ),
    ]
    (artifacts_dir / "portfolio_target.json").write_text(
        json.dumps([w.model_dump(mode="json") for w in weights]), encoding="utf-8"
    )

    sig_resp = client.get("/v1/signals/latest")
    assert sig_resp.status_code == 200
    assert sig_resp.json()["available"] is True
    assert sig_resp.json()["count"] == 1

    port_resp = client.get("/v1/portfolio/target")
    assert port_resp.status_code == 200
    port_body = port_resp.json()
    assert port_body["available"] is True
    assert port_body["count"] == 2
    assert port_body["gross_exposure"] == pytest.approx(0.145)
    assert port_body["net_exposure"] == pytest.approx(-0.055)


def test_api_key_authentication_guard(
    shared_synthetic_lake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(shared_synthetic_lake, tmp_path / "artifacts")

    # Open in local dev when CUPEL_API_KEY is unset
    monkeypatch.delenv("CUPEL_API_KEY", raising=False)
    assert client.get("/v1/risk/status").status_code == 200

    # Protected when CUPEL_API_KEY is set
    monkeypatch.setenv("CUPEL_API_KEY", "secret-cupel-token-2026")
    assert client.get("/v1/risk/status").status_code == 401
    assert (
        client.get("/v1/risk/status", headers={"X-Cupel-API-Key": "wrong-key"}).status_code == 401
    )
    assert (
        client.get(
            "/v1/risk/status", headers={"X-Cupel-API-Key": "secret-cupel-token-2026"}
        ).status_code
        == 200
    )
    # /health and /metrics stay accessible for probes/Prometheus
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


# ---------------------------------------------------------------------------
# 3. Typer CLI Tests & Dashboard Lazy-Import Test
# ---------------------------------------------------------------------------


def test_cli_init_synthetic_pit_audit_and_status(tmp_path: Path) -> None:
    runner = CliRunner()
    data_dir = tmp_path / "cli_pit"
    artifacts_dir = tmp_path / "cli_artifacts"

    init_res = runner.invoke(
        cli_app,
        [
            "init-synthetic",
            "--data-dir",
            str(data_dir),
            "--n-equities",
            "15",
            "--start-year",
            "2022",
            "--end-year",
            "2024",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    assert "prices" in init_res.output

    audit_ok = runner.invoke(cli_app, ["pit-audit", "--data-dir", str(data_dir)])
    assert audit_ok.exit_code == 0, audit_ok.output
    assert "PASS" in audit_ok.output

    status_res = runner.invoke(
        cli_app,
        [
            "status",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(artifacts_dir),
        ],
    )
    assert status_res.exit_code == 0, status_res.output
    assert "VALID" in status_res.output
    assert "CLEAR" in status_res.output

    # Corrupt prices file -> pit-audit must exit non-zero
    prices_path = PITStore(data_dir).table_path(TABLE_PRICES)
    raw = pl.read_parquet(prices_path)
    raw.with_columns((pl.col("close") * 1.05).alias("close")).write_parquet(prices_path)

    audit_fail = runner.invoke(cli_app, ["pit-audit", "--data-dir", str(data_dir)])
    assert audit_fail.exit_code != 0
    assert "FAIL" in audit_fail.output


def test_dashboard_module_lazy_imports_without_streamlit() -> None:
    from cupel.dashboard import quant_lab

    assert len(quant_lab.DASHBOARD_VIEWS) == 4
    assert callable(quant_lab.run_dashboard)

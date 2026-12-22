"""Static dashboard export must copy real artifact figures without inventing values."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_static_dashboard.py"
_SPEC = importlib.util.spec_from_file_location("export_static_dashboard", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
export_dashboard = _MODULE.export_dashboard


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_export_static_dashboard_uses_artifact_values(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    site = tmp_path / "site"
    artifacts.mkdir()

    _write_json(
        artifacts / "e2e_summary.json",
        {
            "as_of": "2025-12-31",
            "phase0_passed": True,
            "phase2_nav_after": 19876.54,
            "phase3_vol_regime": "NORMAL",
            "phase3_vol_throttle": 0.91,
        },
    )
    _write_json(
        artifacts / "gate1_report.json",
        {
            "gate_name": "hard_gate_1",
            "passed": False,
            "metrics": {
                "net_sharpe": 0.291,
                "dsr": 0.825,
                "pbo": 0.633,
                "ff5_alpha_tstat": 0.518,
            },
            "thresholds": {
                "min_sharpe": 1.0,
                "min_dsr": 0.95,
                "max_pbo": 0.10,
                "min_ff5_tstat": 2.5,
            },
            "details": "Gate 1 recorded FAIL on synthetic data.",
        },
    )
    _write_json(
        artifacts / "gate2_report.json",
        {
            "gate_name": "hard_gate_2",
            "passed": False,
            "metrics": {"realized_slippage_bps": 1.607, "expected_slippage_bps": 0.033},
            "thresholds": {"max_rel_deviation": 0.15},
            "details": "Gate 2 recorded FAIL on synthetic data.",
        },
    )
    _write_json(
        artifacts / "gate3_report.json",
        {
            "gate_name": "hard_gate_3",
            "passed": False,
            "metrics": {"sharpe_lift": 0.001, "maxdd_reduction": 0.083},
            "thresholds": {"min_sharpe_lift": 0.15, "min_maxdd_reduction": 0.15},
            "details": "Gate 3 recorded FAIL on synthetic data.",
        },
    )
    _write_json(
        artifacts / "signals_latest.json",
        {
            "as_of": "2025-12-31",
            "signals": [
                {
                    "date": "2025-12-31",
                    "permaticker": 1,
                    "ticker": "AAA",
                    "score": 1.25,
                    "expected_return": 0.01,
                    "vol_20d": 0.2,
                    "sector": "Technology",
                    "model_id": "gbdt_ensemble_e2e",
                }
            ],
        },
    )
    _write_json(
        artifacts / "portfolio_target.json",
        {
            "as_of": "2025-12-31",
            "weights": [
                {
                    "date": "2025-12-31",
                    "permaticker": 1,
                    "ticker": "AAA",
                    "target_weight": 0.05,
                    "side": "long",
                    "is_hedge": False,
                },
                {
                    "date": "2025-12-31",
                    "permaticker": 0,
                    "ticker": "SPY",
                    "target_weight": -0.3,
                    "side": "short",
                    "is_hedge": True,
                },
            ],
        },
    )
    _write_json(
        artifacts / "kill_switch.json",
        {
            "level": "none",
            "active": False,
            "reason": "",
            "triggered_by": "run-e2e",
            "nav_usd": 19876.54,
            "drawdown": 0.0,
            "updated_at": "2026-12-22T00:00:00+00:00",
        },
    )

    html_path = export_dashboard(artifacts, site, pit_audit_passed=True)
    html = html_path.read_text(encoding="utf-8")

    assert "synthetic offline output" in html
    assert "0.291" in html
    assert "0.825" in html
    assert "0.633" in html
    assert "0.518" in html
    assert "1.607" in html
    assert "0.033" in html
    assert "AAA" in html
    assert "SPY" in html
    assert "19876.54" in html
    assert "run-e2e" in html
    assert "FastAPI analytics portal" in html
    assert "Streamlit Quant Lab" in html
    assert (site / "artifacts" / "gate1_report.json").is_file()
    copied = json.loads((site / "artifacts" / "gate1_report.json").read_text(encoding="utf-8"))
    assert copied["metrics"]["net_sharpe"] == 0.291
    assert copied["thresholds"]["min_sharpe"] == 1.0

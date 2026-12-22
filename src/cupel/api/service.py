"""Core portal service coordinating PITStore, Hard Gates, Risk Kill-Switch, and Artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from cupel import __version__
from cupel.api.drift import evaluate_drift_health
from cupel.api.metrics import CupelMetrics, create_metrics_registry
from cupel.config import CupelSettings
from cupel.data.pit_store import PITStore
from cupel.data.quality import run_pit_qa
from cupel.portfolio.risk import KillSwitchLevel as SupervisorLevel
from cupel.portfolio.risk import RiskSupervisor
from cupel.schemas import AlphaPrediction, GateCheckResult, PortfolioWeight, ValidationSummary

KillSwitchLevel = Literal["none", "soft", "hard", "daily_kill"]

KILL_SWITCH_FILENAME = "kill_switch.json"


class KillSwitchState(BaseModel):
    """Persisted emergency kill-switch and live portfolio risk telemetry state."""

    model_config = ConfigDict(extra="forbid")

    level: KillSwitchLevel = "none"
    active: bool = False
    reason: str = ""
    triggered_by: str = "system"
    nav_usd: float = Field(default=20_000.0, ge=0.0)
    drawdown: float = Field(default=0.0, le=0.0, ge=-1.0)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _atomic_write_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _serialize_record(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in row.items():
        if isinstance(val, datetime):
            out[key] = val.isoformat()
        elif isinstance(val, date):
            out[key] = val.isoformat()
        else:
            out[key] = val
    return out


class CupelPortalService:
    """Domain service backing the FastAPI B2B portal, Quant Lab dashboard, and CLI."""

    def __init__(
        self,
        settings: CupelSettings | None = None,
        metrics: CupelMetrics | None = None,
    ) -> None:
        self.settings = settings if settings is not None else CupelSettings()
        self.settings.ensure_dirs()
        self.store = PITStore(self.settings.data_dir)
        self.metrics = metrics if metrics is not None else create_metrics_registry()
        self._sync_initial_metrics()

    @property
    def kill_switch_path(self) -> Path:
        return self.settings.artifacts_dir / KILL_SWITCH_FILENAME

    def _sync_initial_metrics(self) -> None:
        ks_state = self.get_kill_switch_state()
        self.metrics.set_kill_switch(ks_state.level)
        self.metrics.set_portfolio_nav(ks_state.nav_usd)
        self.metrics.set_portfolio_drawdown(ks_state.drawdown)

    def get_health(self) -> dict[str, Any]:
        manifest_check = self.store.verify_manifests()
        manifest = self.store.load_manifest()
        return {
            "status": "ok",
            "version": __version__,
            "checked_at": datetime.now(UTC).isoformat(),
            "data_dir": str(self.settings.data_dir),
            "artifacts_dir": str(self.settings.artifacts_dir),
            "manifest_integrity": {
                "passed": manifest_check.passed,
                "tables_checked": int(manifest_check.metrics.get("tables_checked", 0.0)),
                "tables": sorted(manifest.tables.keys()),
                "details": manifest_check.details,
            },
        }

    def get_universe(self, as_of: date, *, sp500_only: bool = True) -> dict[str, Any]:
        df = self.store.get_universe(as_of, sp500_only=sp500_only)
        records = [_serialize_record(row) for row in df.to_dicts()]
        return {
            "as_of": as_of.isoformat(),
            "sp500_only": sp500_only,
            "count": len(records),
            "universe": records,
        }

    def run_pit_audit(self) -> dict[str, Any]:
        manifests = self.store.verify_manifests()
        qa = run_pit_qa(self.store)
        passed = bool(manifests.passed and qa.passed)
        self.metrics.set_pit_audit(passed)
        return {
            "passed": passed,
            "checked_at": datetime.now(UTC).isoformat(),
            "manifests": manifests.model_dump(mode="json"),
            "qa": qa.model_dump(mode="json"),
        }

    def _supervisor(self) -> RiskSupervisor:
        return RiskSupervisor(
            settings=self.settings,
            state_path=self.settings.artifacts_dir / "risk_supervisor_state.sqlite",
            initial_nav=self.settings.capital_usd,
        )

    def get_kill_switch_state(self) -> KillSwitchState:
        supervisor = self._supervisor()
        triggered_by = "system"
        if self.kill_switch_path.exists():
            try:
                projected = KillSwitchState.model_validate_json(
                    self.kill_switch_path.read_text(encoding="utf-8")
                )
                triggered_by = projected.triggered_by
            except Exception:
                triggered_by = "system"
        level = supervisor.level.to_schema_literal()
        return KillSwitchState(
            level=level,
            active=level != "none",
            reason=supervisor.triggered_reason,
            triggered_by=triggered_by,
            nav_usd=max(supervisor.last_nav, 0.0),
            drawdown=min(0.0, supervisor.current_drawdown_pct),
        )

    def get_risk_status(self) -> dict[str, Any]:
        state = self.get_kill_switch_state()
        self.metrics.set_kill_switch(state.level)
        self.metrics.set_portfolio_nav(state.nav_usd)
        self.metrics.set_portfolio_drawdown(state.drawdown)
        return {
            "kill_switch": state.model_dump(mode="json"),
            "limits": {
                "capital_usd": self.settings.capital_usd,
                "min_positions": self.settings.min_positions,
                "max_positions": self.settings.max_positions,
                "max_single_weight": self.settings.max_single_weight,
                "max_sector_weight": self.settings.max_sector_weight,
                "max_gross_leverage": self.settings.max_gross_leverage,
                "daily_kill_pct": self.settings.daily_kill_pct,
                "soft_dd_pct": self.settings.soft_dd_pct,
                "hard_dd_pct": self.settings.hard_dd_pct,
            },
        }

    def set_kill_switch(
        self,
        *,
        level: KillSwitchLevel,
        reason: str = "",
        triggered_by: str = "operator",
        nav_usd: float | None = None,
        drawdown: float | None = None,
    ) -> dict[str, Any]:
        prev = self.get_kill_switch_state()
        supervisor = self._supervisor()
        if nav_usd is not None:
            supervisor.update_portfolio_state(float(nav_usd))
        supervisor.set_operator_level(SupervisorLevel.from_schema_literal(level), reason=reason)
        state = KillSwitchState(
            level=level,
            active=level != "none",
            reason=reason,
            triggered_by=triggered_by,
            nav_usd=prev.nav_usd if nav_usd is None else float(nav_usd),
            drawdown=prev.drawdown if drawdown is None else float(drawdown),
            updated_at=datetime.now(UTC),
        )
        _atomic_write_json(self.kill_switch_path, state.model_dump_json(indent=2))
        return self.get_risk_status()

    def evaluate_drift(
        self,
        *,
        feature_name: str,
        expected: list[float],
        actual: list[float],
        signal_series: list[float] | None = None,
        forward_returns: list[float] | None = None,
        bins: int = 10,
        window: int = 60,
    ) -> dict[str, Any]:
        result = evaluate_drift_health(
            expected=expected,
            actual=actual,
            signal_series=signal_series,
            forward_returns=forward_returns,
            bins=bins,
            window=window,
        )
        self.metrics.observe_feature_psi(result["psi"])
        if result["rolling_ic_60d"] is not None:
            self.metrics.set_rolling_ic_60d(result["rolling_ic_60d"])
        return {
            "feature_name": feature_name,
            "evaluated_at": datetime.now(UTC).isoformat(),
            **result,
        }

    def _find_artifact_json(self, candidates: tuple[str, ...]) -> tuple[Path | None, Any]:
        search_roots = (self.settings.artifacts_dir, self.settings.artifacts_dir / "reports")
        for root in search_roots:
            for name in candidates:
                path = root / name
                if path.is_file():
                    return path, json.loads(path.read_text(encoding="utf-8"))
        return None, None

    def _summarize_saved_gate(
        self,
        gate_key: str,
        gate_name: str,
        candidates: tuple[str, ...],
    ) -> dict[str, Any]:
        path, payload = self._find_artifact_json(candidates)
        if path is None or payload is None:
            return {
                "gate_key": gate_key,
                "gate_name": gate_name,
                "status": "PENDING",
                "passed": False,
                "metrics": {},
                "details": f"No saved artifact found in {self.settings.artifacts_dir}.",
                "source": None,
            }

        # Support GateCheckResult, ValidationSummary, or generic report dict.
        if isinstance(payload, dict):
            if "gate_passed" in payload and "net_sharpe" in payload:
                summary = ValidationSummary.model_validate(payload)
                passed = summary.gate_passed
                metrics = {
                    "net_sharpe": summary.net_sharpe,
                    "cagr": summary.cagr,
                    "max_drawdown": summary.max_drawdown,
                    "dsr": summary.dsr,
                    "pbo": summary.pbo,
                    "ff5_alpha_tstat": summary.ff5_alpha_tstat,
                    "annual_turnover": summary.annual_turnover,
                }
                details = "Loaded ValidationSummary report."
            elif "passed" in payload and "gate_name" in payload:
                gate_res = GateCheckResult.model_validate(payload)
                passed = gate_res.passed
                metrics = gate_res.metrics
                details = gate_res.details
            else:
                passed = bool(payload.get("passed", payload.get("gate_passed", False)))
                raw_metrics = payload.get("metrics", {})
                metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
                details = str(payload.get("details", "Loaded artifact report."))
        else:
            passed = False
            metrics = {}
            details = f"Unexpected JSON payload format in {path.name}."

        return {
            "gate_key": gate_key,
            "gate_name": gate_name,
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "metrics": metrics,
            "details": details,
            "source": str(path),
        }

    def get_gates_summary(self) -> dict[str, Any]:
        # Gate 0: live PIT store manifest + Pandera QA check
        manifest = self.store.load_manifest()
        if manifest.tables:
            qa_res = run_pit_qa(self.store)
            gate_0 = {
                "gate_key": "gate_0",
                "gate_name": "Hard Gate 0: Bitemporal PIT Data Lake",
                "status": "PASS" if qa_res.passed else "FAIL",
                "passed": qa_res.passed,
                "metrics": qa_res.metrics,
                "details": qa_res.details,
                "source": str(self.store.manifest_path),
            }
        else:
            gate_0 = {
                "gate_key": "gate_0",
                "gate_name": "Hard Gate 0: Bitemporal PIT Data Lake",
                "status": "PENDING",
                "passed": False,
                "metrics": {"tables_validated": 0.0},
                "details": "PIT lake has not been initialized yet.",
                "source": str(self.settings.data_dir),
            }

        gate_1 = self._summarize_saved_gate(
            "gate_1",
            "Hard Gate 1: Alpha Research & CPCV Validation",
            ("gate1_report.json", "validation_summary.json", "phase1_gate.json"),
        )
        gate_2 = self._summarize_saved_gate(
            "gate_2",
            "Hard Gate 2: Paper/Shadow Execution Slippage Parity",
            ("gate2_report.json", "portfolio_gate.json", "phase2_gate.json"),
        )
        gate_3 = self._summarize_saved_gate(
            "gate_3",
            "Hard Gate 3: Alternative Data Signal Lift",
            ("gate3_report.json", "execution_gate.json", "phase3_gate.json"),
        )

        ks_state = self.get_kill_switch_state()
        gate_4_passed = not ks_state.active
        gate_4 = {
            "gate_key": "gate_4",
            "gate_name": "Hard Gate 4: API Portal, Telemetry & Kill-Switch",
            "status": "PASS" if gate_4_passed else "FAIL",
            "passed": gate_4_passed,
            "metrics": {
                "kill_switch_active": 1.0 if ks_state.active else 0.0,
                "nav_usd": ks_state.nav_usd,
                "drawdown": ks_state.drawdown,
            },
            "details": (
                "Portal operational with kill-switch clear."
                if gate_4_passed
                else f"Kill-switch active ({ks_state.level}): {ks_state.reason}"
            ),
            "source": str(self.kill_switch_path),
        }

        gates = {
            "gate_0": gate_0,
            "gate_1": gate_1,
            "gate_2": gate_2,
            "gate_3": gate_3,
            "gate_4": gate_4,
        }
        overall_ready = all(g["passed"] for g in gates.values())
        return {
            "overall_ready": overall_ready,
            "generated_at": datetime.now(UTC).isoformat(),
            "gates": gates,
        }

    def _load_records_from_artifacts(
        self,
        json_candidates: tuple[str, ...],
        parquet_candidates: tuple[str, ...],
        list_key: str,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        path, payload = self._find_artifact_json(json_candidates)
        if path is not None and payload is not None:
            if isinstance(payload, list):
                return str(path), payload
            if isinstance(payload, dict) and isinstance(payload.get(list_key), list):
                return str(path), payload[list_key]

        for name in parquet_candidates:
            pq_path = self.settings.artifacts_dir / name
            if pq_path.is_file():
                df = pl.read_parquet(pq_path)
                return str(pq_path), df.to_dicts()

        return None, []

    def get_latest_signals(self) -> dict[str, Any]:
        source, raw_rows = self._load_records_from_artifacts(
            ("signals_latest.json", "latest_signals.json", "signals/latest.json"),
            ("signals_latest.parquet", "latest_signals.parquet"),
            "signals",
        )
        if not raw_rows:
            return {
                "available": False,
                "as_of": None,
                "count": 0,
                "source": source,
                "signals": [],
            }

        validated = [AlphaPrediction.model_validate(row) for row in raw_rows]
        latest_date = max(item.date for item in validated)
        return {
            "available": True,
            "as_of": latest_date.isoformat(),
            "count": len(validated),
            "source": source,
            "signals": [item.model_dump(mode="json") for item in validated],
        }

    def get_portfolio_target(self) -> dict[str, Any]:
        source, raw_rows = self._load_records_from_artifacts(
            ("portfolio_target.json", "target_weights.json", "portfolio/target.json"),
            ("portfolio_target.parquet", "target_weights.parquet"),
            "weights",
        )
        if not raw_rows:
            return {
                "available": False,
                "as_of": None,
                "count": 0,
                "gross_exposure": 0.0,
                "net_exposure": 0.0,
                "source": source,
                "weights": [],
            }

        validated = [PortfolioWeight.model_validate(row) for row in raw_rows]
        latest_date = max(item.date for item in validated)
        gross = float(sum(abs(w.target_weight) for w in validated))
        net = float(sum(w.target_weight for w in validated))
        return {
            "available": True,
            "as_of": latest_date.isoformat(),
            "count": len(validated),
            "gross_exposure": round(gross, 6),
            "net_exposure": round(net, 6),
            "source": source,
            "weights": [item.model_dump(mode="json") for item in validated],
        }

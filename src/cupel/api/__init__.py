"""FastAPI analytics service, drift telemetry, and Prometheus metrics (Phase 4)."""

from cupel.api.app import create_app
from cupel.api.drift import (
    compute_ks_drift,
    compute_psi,
    compute_rolling_ic,
    evaluate_drift_health,
)
from cupel.api.metrics import CupelMetrics, create_metrics_registry
from cupel.api.service import CupelPortalService, KillSwitchState

__all__ = [
    "CupelMetrics",
    "CupelPortalService",
    "KillSwitchState",
    "compute_ks_drift",
    "compute_psi",
    "compute_rolling_ic",
    "create_app",
    "create_metrics_registry",
    "evaluate_drift_health",
]

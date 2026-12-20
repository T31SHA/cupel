"""Prometheus metrics registry and telemetry exporters for Project Cupel."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)

KILL_SWITCH_LEVEL_MAP: dict[str, float] = {
    "none": 0.0,
    "soft": 1.0,
    "hard": 2.0,
    "daily_kill": 3.0,
}


class CupelMetrics:
    """Isolated Prometheus telemetry registry for the Cupel API and risk monitors."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self._max_psi: float = 0.0

        self.pit_audit_pass = Gauge(
            "cupel_pit_audit_pass",
            "1 if the latest PIT Pandera & SHA-256 manifest audit passed, else 0.",
            registry=self.registry,
        )
        self.portfolio_nav_usd = Gauge(
            "cupel_portfolio_nav_usd",
            "Current portfolio Net Asset Value in USD.",
            registry=self.registry,
        )
        self.portfolio_drawdown = Gauge(
            "cupel_portfolio_drawdown",
            "Current portfolio peak-to-trough drawdown fraction (0.0 to -1.0).",
            registry=self.registry,
        )
        self.kill_switch_level = Gauge(
            "cupel_kill_switch_level",
            "Active emergency kill-switch severity (0=none, 1=soft, 2=hard, 3=daily_kill).",
            registry=self.registry,
        )
        self.rolling_ic_60d = Gauge(
            "cupel_rolling_ic_60d",
            "Latest rolling 60-day Spearman rank Information Coefficient.",
            registry=self.registry,
        )
        self.feature_psi_max = Gauge(
            "cupel_feature_psi_max",
            "Maximum observed feature Population Stability Index (PSI).",
            registry=self.registry,
        )
        self.api_requests_total = Counter(
            "cupel_api_requests_total",
            "Total HTTP API requests served by the Cupel portal.",
            labelnames=("method", "path", "status"),
            registry=self.registry,
        )

        # Initialize deterministic baseline values so all metrics appear on first scrape.
        self.pit_audit_pass.set(0.0)
        self.portfolio_nav_usd.set(0.0)
        self.portfolio_drawdown.set(0.0)
        self.kill_switch_level.set(0.0)
        self.rolling_ic_60d.set(0.0)
        self.feature_psi_max.set(0.0)

    def set_pit_audit(self, passed: bool) -> None:
        self.pit_audit_pass.set(1.0 if passed else 0.0)

    def set_portfolio_nav(self, nav_usd: float) -> None:
        self.portfolio_nav_usd.set(float(nav_usd))

    def set_portfolio_drawdown(self, drawdown: float) -> None:
        self.portfolio_drawdown.set(float(drawdown))

    def set_kill_switch(self, level: str) -> None:
        self.kill_switch_level.set(KILL_SWITCH_LEVEL_MAP.get(level, 0.0))

    def set_rolling_ic_60d(self, ic: float) -> None:
        self.rolling_ic_60d.set(float(ic))

    def observe_feature_psi(self, psi: float) -> None:
        val = float(psi)
        if val > self._max_psi:
            self._max_psi = val
        self.feature_psi_max.set(self._max_psi)

    def record_request(self, method: str, path: str, status_code: int) -> None:
        self.api_requests_total.labels(
            method=method.upper(),
            path=path,
            status=str(status_code),
        ).inc()

    def render_latest(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


def create_metrics_registry() -> CupelMetrics:
    """Create a fresh, test-isolated Prometheus metrics registry."""
    return CupelMetrics()

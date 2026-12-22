"""FastAPI B2B Analytics, Regime-Risk, and Signal Portal application factory."""

from __future__ import annotations

import os
import secrets
from datetime import date
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from cupel import __version__
from cupel.api.metrics import CupelMetrics, create_metrics_registry
from cupel.api.service import CupelPortalService, KillSwitchLevel
from cupel.config import CupelSettings


class KillSwitchUpdateRequest(BaseModel):
    """Request payload for updating or clearing the emergency kill-switch."""

    model_config = ConfigDict(extra="forbid")

    level: KillSwitchLevel
    reason: str = ""
    triggered_by: str = "operator"
    nav_usd: float | None = Field(default=None, ge=0.0)
    drawdown: float | None = Field(default=None, le=0.0, ge=-1.0)


class DriftEvaluationRequest(BaseModel):
    """Request payload for live PSI, KS, and rolling 60d IC drift telemetry."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = "composite_alpha"
    expected: list[float] = Field(min_length=2)
    actual: list[float] = Field(min_length=2)
    signal_series: list[float] | None = None
    forward_returns: list[float] | None = None
    bins: int = Field(default=10, ge=2, le=100)
    window: int = Field(default=60, ge=2, le=500)


def _verify_api_key(
    x_cupel_api_key: Annotated[str | None, Header(alias="X-Cupel-API-Key")] = None,
) -> None:
    """Enforce X-Cupel-API-Key when CUPEL_API_KEY is configured; open in local dev when unset."""
    expected_key = os.getenv("CUPEL_API_KEY")
    if not expected_key:
        return
    if x_cupel_api_key is None or not secrets.compare_digest(x_cupel_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Cupel-API-Key header.",
        )


def create_app(
    settings: CupelSettings | None = None,
    *,
    metrics: CupelMetrics | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance with isolated metrics & service state."""
    resolved_settings = settings if settings is not None else CupelSettings()
    resolved_metrics = metrics if metrics is not None else create_metrics_registry()
    portal_service = CupelPortalService(settings=resolved_settings, metrics=resolved_metrics)

    app = FastAPI(
        title="Cupel B2B Analytics & Risk Portal",
        version=__version__,
        description=(
            "Systematic quantitative equity, bitemporal PIT audit, drift telemetry, "
            "and regime-risk portal for Project Cupel."
        ),
    )
    app.state.settings = resolved_settings
    app.state.metrics = resolved_metrics
    app.state.service = portal_service

    @app.middleware("http")
    async def _prometheus_request_counter(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        resolved_metrics.record_request(request.method, route_path, response.status_code)
        return response

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, Any]:
        return portal_service.get_health()

    @app.get("/metrics", tags=["ops"])
    def prometheus_metrics() -> Response:
        payload, media_type = resolved_metrics.render_latest()
        return Response(content=payload, media_type=media_type)

    auth_dep = [Depends(_verify_api_key)]

    @app.get("/v1/universe", tags=["pit"], dependencies=auth_dep)
    def get_universe(
        as_of: Annotated[
            date | None,
            Query(description="Point-in-time decision date (YYYY-MM-DD). Defaults to today."),
        ] = None,
        sp500_only: Annotated[bool, Query()] = True,
    ) -> dict[str, Any]:
        target_date = as_of if as_of is not None else date.today()
        try:
            return portal_service.get_universe(target_date, sp500_only=sp500_only)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.post("/v1/pit/audit", tags=["pit"], dependencies=auth_dep)
    def run_pit_audit() -> dict[str, Any]:
        return portal_service.run_pit_audit()

    @app.get("/v1/gates/summary", tags=["gates"], dependencies=auth_dep)
    def get_gates_summary() -> dict[str, Any]:
        return portal_service.get_gates_summary()

    @app.get("/v1/risk/status", tags=["risk"], dependencies=auth_dep)
    def get_risk_status() -> dict[str, Any]:
        return portal_service.get_risk_status()

    @app.post("/v1/risk/kill-switch", tags=["risk"], dependencies=auth_dep)
    def trigger_kill_switch(payload: KillSwitchUpdateRequest) -> dict[str, Any]:
        return portal_service.set_kill_switch(
            level=payload.level,
            reason=payload.reason,
            triggered_by=payload.triggered_by,
            nav_usd=payload.nav_usd,
            drawdown=payload.drawdown,
        )

    @app.post("/v1/analytics/drift", tags=["analytics"], dependencies=auth_dep)
    def analyze_drift(payload: DriftEvaluationRequest) -> dict[str, Any]:
        try:
            return portal_service.evaluate_drift(
                feature_name=payload.feature_name,
                expected=payload.expected,
                actual=payload.actual,
                signal_series=payload.signal_series,
                forward_returns=payload.forward_returns,
                bins=payload.bins,
                window=payload.window,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.get("/v1/signals/latest", tags=["signals"], dependencies=auth_dep)
    def get_latest_signals() -> dict[str, Any]:
        return portal_service.get_latest_signals()

    @app.get("/v1/portfolio/target", tags=["portfolio"], dependencies=auth_dep)
    def get_portfolio_target() -> dict[str, Any]:
        return portal_service.get_portfolio_target()

    return app

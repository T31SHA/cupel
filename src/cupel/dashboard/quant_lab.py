"""Streamlit Quant Lab Dashboard for Project Cupel (4 interactive views).

All optional UI dependencies (`streamlit`, `plotly`) are lazy-imported inside
`run_dashboard()` so core package imports and test suites run cleanly without
the `[ui]` extra installed.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from cupel.api.drift import evaluate_drift_health
from cupel.api.service import CupelPortalService, KillSwitchLevel
from cupel.config import CupelSettings
from cupel.schemas import (
    DEFAULT_MACRO_SERIES,
    HEDGE_TICKER,
    TABLE_MACRO,
    TABLE_PRICES,
    TRACK_B_ETFS,
)

DASHBOARD_VIEWS: tuple[str, ...] = (
    "PIT Data Lake & Gate 0",
    "Factor/Alpha & CPCV Gates",
    "Risk & Kill-Switch Console",
    "Track B Climate/Geospatial Monitor",
)


def _try_import_plotly() -> Any:
    try:
        import plotly.express as px  # type: ignore[import-not-found]

        return px
    except ImportError:
        return None


def _render_pit_gate0_view(st: Any, px: Any, service: CupelPortalService) -> None:
    st.header("PIT Data Lake & Hard Gate 0")
    health = service.get_health()
    integrity = health["manifest_integrity"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Manifest Integrity", "PASS" if integrity["passed"] else "FAIL")
    col2.metric("Registered Tables", str(integrity["tables_checked"]))
    col3.metric("Data Dir", str(service.settings.data_dir))

    if st.button("Run Live Gate 0 PIT Audit", type="primary"):
        audit = service.run_pit_audit()
        if audit["passed"]:
            st.success("Gate 0 PIT Pandera QA + SHA-256 manifests PASSED.")
        else:
            st.error(f"Gate 0 audit FAILED: {audit['qa']['details']}")
        st.json(audit)

    manifest = service.store.load_manifest()
    if manifest.tables:
        st.subheader("Immutable Parquet Table Manifests")
        rows = [
            {
                "table": name,
                "rows": entry.row_count,
                "columns": len(entry.columns),
                "sha256_prefix": entry.sha256[:12],
                "max_available_time": (
                    entry.max_available_time.isoformat() if entry.max_available_time else ""
                ),
            }
            for name, entry in sorted(manifest.tables.items())
        ]
        st.dataframe(rows, use_container_width=True)

        st.subheader("Survivorship-Free PIT Universe Explorer")
        as_of_val: date = st.date_input("Decision Date (as_of)", value=date(2024, 12, 31))
        sp500_only: bool = st.checkbox("S&P 500 Constituents Only", value=True)
        try:
            uni = service.get_universe(as_of_val, sp500_only=sp500_only)
            st.caption(f"Investable securities as of {uni['as_of']}: {uni['count']}")
            if uni["universe"]:
                st.dataframe(uni["universe"], use_container_width=True)
                sec_counts = (
                    pl.DataFrame(uni["universe"])
                    .group_by("sector")
                    .agg(pl.len().alias("count"))
                    .sort("count", descending=True)
                )
                if px is not None:
                    fig = px.bar(
                        sec_counts.to_pandas(),
                        x="sector",
                        y="count",
                        title="Sector Composition (PIT)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(sec_counts.to_pandas().set_index("sector"))
        except FileNotFoundError as exc:
            st.warning(str(exc))
    else:
        st.info(
            "PIT store is empty. Run `cupel init-synthetic` to initialize the 12-year PIT lake."
        )


def _render_alpha_gates_view(st: Any, px: Any, service: CupelPortalService) -> None:
    st.header("Factor/Alpha Signals, Hard Gates 0-4 & Drift Telemetry")
    summary = service.get_gates_summary()

    st.metric("Overall Release Readiness", "READY" if summary["overall_ready"] else "BLOCKED")
    gate_rows = [
        {
            "Gate": g["gate_name"],
            "Status": g["status"],
            "Details": g["details"],
            "Source": g["source"] or "-",
        }
        for g in summary["gates"].values()
    ]
    st.dataframe(gate_rows, use_container_width=True)

    st.subheader("Latest Alpha Predictions")
    signals_payload = service.get_latest_signals()
    if signals_payload["available"]:
        st.caption(
            f"As of {signals_payload['as_of']} ({signals_payload['count']} predictions)"
        )
        st.dataframe(signals_payload["signals"], use_container_width=True)
        scores = [float(s["score"]) for s in signals_payload["signals"]]
        if px is not None and scores:
            fig = px.histogram(x=scores, nbins=20, title="Cross-Sectional Alpha Score Distribution")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No saved alpha predictions found in artifacts_dir yet.")

    st.subheader("Interactive Drift & Alpha-Decay Simulator")
    shift_sigma = st.slider("Injected Distribution Mean Shift (sigma)", 0.0, 2.5, 0.0, 0.1)
    ic_strength = st.slider("Signal-to-Return Linear Coupling", -0.5, 1.0, 0.35, 0.05)

    rng = np.random.default_rng(42)
    expected = rng.normal(0.0, 1.0, size=500)
    actual = rng.normal(shift_sigma, 1.0, size=500)
    sig = rng.normal(0.0, 1.0, size=120)
    fwd = ic_strength * sig + rng.normal(0.0, 1.0, size=120)

    drift = evaluate_drift_health(expected, actual, sig, fwd, window=60)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Health Status", drift["status"])
    d2.metric("PSI", f"{drift['psi']:.4f}")
    d3.metric("KS p-value", f"{drift['ks']['p_value']:.4g}")
    ic_val = drift["rolling_ic_60d"]
    d4.metric("Rolling 60d IC", f"{ic_val:.4f}" if ic_val is not None else "N/A")
    if drift["alert_reasons"]:
        st.warning("Alerts: " + " | ".join(drift["alert_reasons"]))


def _render_risk_console_view(st: Any, px: Any, service: CupelPortalService) -> None:
    st.header("Risk Policy & Emergency Kill-Switch Console")
    risk = service.get_risk_status()
    ks = risk["kill_switch"]
    limits = risk["limits"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kill-Switch Level", ks["level"].upper())
    c2.metric("Active", "YES" if ks["active"] else "NO")
    c3.metric("NAV (USD)", f"${ks['nav_usd']:,.2f}")
    c4.metric("Drawdown", f"{ks['drawdown'] * 100:.2f}%")

    if ks["active"]:
        st.error(f"EMERGENCY KILL-SWITCH ACTIVE ({ks['level']}): {ks['reason']}")
    else:
        st.success("Trading risk envelope clear (kill-switch level: NONE).")

    with st.form("kill_switch_form"):
        st.subheader("Update Kill-Switch State")
        level_options: list[KillSwitchLevel] = ["none", "soft", "hard", "daily_kill"]
        selected_level: KillSwitchLevel = st.selectbox(
            "Level",
            options=level_options,
            index=level_options.index(ks["level"]),
        )
        reason = st.text_input("Reason", value=ks["reason"])
        triggered_by = st.text_input("Operator", value=ks["triggered_by"])
        submitted = st.form_submit_button("Apply Kill-Switch State")
        if submitted:
            service.set_kill_switch(
                level=selected_level,
                reason=reason,
                triggered_by=triggered_by,
            )
            st.success(f"Persisted kill-switch level '{selected_level}'.")

    st.subheader("Stage 1 Mandate Limits")
    st.json(limits)

    st.subheader("Target Portfolio Weights")
    target = service.get_portfolio_target()
    if target["available"]:
        st.caption(
            f"As of {target['as_of']} | Gross: {target['gross_exposure']:.2%} | "
            f"Net: {target['net_exposure']:.2%}"
        )
        st.dataframe(target["weights"], use_container_width=True)
        if px is not None and target["weights"]:
            w_df = pl.DataFrame(target["weights"]).to_pandas()
            fig = px.bar(w_df, x="ticker", y="target_weight", color="side", title="Target Weights")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No saved target portfolio weights found in artifacts_dir yet.")


def _render_track_b_view(st: Any, px: Any, service: CupelPortalService) -> None:
    st.header("Track B Climate, Commodity & Geospatial ETF Monitor")
    store = service.store
    if not store.has_table(TABLE_PRICES):
        st.info("No PIT prices table available. Run `cupel init-synthetic` first.")
        return

    symbols = [HEDGE_TICKER, *TRACK_B_ETFS]
    raw_prices = store.read_raw_table(TABLE_PRICES)
    etf_prices = raw_prices.filter(pl.col("ticker").is_in(symbols)).sort(["ticker", "date"])
    if etf_prices.is_empty():
        st.warning("No Track B ETF rows found in the prices table.")
        return

    max_date: date = etf_prices["date"].max()  # type: ignore[assignment]
    lookback_days = st.slider("Lookback Window (Calendar Days)", 90, 1825, 365, 30)
    start_cutoff = max_date - timedelta(days=lookback_days)
    window_df = etf_prices.filter(pl.col("date") >= start_cutoff)

    norm_df = window_df.with_columns(
        (pl.col("closeadj") / pl.col("closeadj").first().over("ticker")).alias("indexed_nav")
    )

    if px is not None:
        fig = px.line(
            norm_df.to_pandas(),
            x="date",
            y="indexed_nav",
            color="ticker",
            title="Track B ETF & SPY Normalized Performance (Base = 1.0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        pivoted = norm_df.pivot(on="ticker", index="date", values="indexed_nav").sort("date")
        st.line_chart(pivoted.to_pandas().set_index("date"))

    summary_df = (
        norm_df.with_columns(
            pl.col("closeadj").pct_change().over("ticker").alias("daily_ret")
        )
        .group_by("ticker")
        .agg(
            [
                pl.col("closeadj").last().alias("last_close"),
                (pl.col("indexed_nav").last() - 1.0).alias("period_return"),
                (pl.col("daily_ret").std() * np.sqrt(252.0)).alias("ann_vol"),
            ]
        )
        .sort("ticker")
    )
    st.subheader("Track B ETF Risk/Return Snapshot")
    st.dataframe(summary_df.to_dicts(), use_container_width=True)

    if store.has_table(TABLE_MACRO):
        macro_pit = store.get_macro_pit(max_date, series_ids=DEFAULT_MACRO_SERIES)
        if not macro_pit.is_empty():
            latest_macro = (
                macro_pit.sort(["series_id", "date"])
                .group_by("series_id")
                .agg(
                    [
                        pl.col("date").last().alias("latest_date"),
                        pl.col("value").last().alias("latest_value"),
                    ]
                )
                .sort("series_id")
            )
            st.subheader("ALFRED Macro & Climate Regime Indicators (PIT)")
            st.dataframe(latest_macro.to_dicts(), use_container_width=True)


def run_dashboard(settings: CupelSettings | None = None) -> None:
    """Launch the 4-view Project Cupel Streamlit Quant Lab dashboard."""
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is required for the Quant Lab dashboard. "
            "Install optional UI dependencies with: uv sync --extra ui"
        ) from exc

    px = _try_import_plotly()
    service = CupelPortalService(settings=settings)

    st.set_page_config(page_title="Cupel Quant Lab", layout="wide")
    st.sidebar.title("Project Cupel Quant Lab")
    selected_view: str = st.sidebar.radio("Workspace View", DASHBOARD_VIEWS)

    if selected_view == DASHBOARD_VIEWS[0]:
        _render_pit_gate0_view(st, px, service)
    elif selected_view == DASHBOARD_VIEWS[1]:
        _render_alpha_gates_view(st, px, service)
    elif selected_view == DASHBOARD_VIEWS[2]:
        _render_risk_console_view(st, px, service)
    else:
        _render_track_b_view(st, px, service)


if __name__ == "__main__":
    run_dashboard()

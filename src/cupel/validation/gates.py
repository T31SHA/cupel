"""TrialLedger (SQLite), Hard Gate 1 evaluation, and end-to-end Phase 1 validation pipeline."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cupel.data.pit_store import PITStore
from cupel.features.cross_sectional import build_cross_sectional_features
from cupel.models.gbdt_alpha import GBDTHyperparameters, WalkForwardGBDTEnsemble
from cupel.schemas import (
    HEDGE_TICKER,
    TABLE_PRICES,
    GateCheckResult,
    ValidationSummary,
)
from cupel.validation.cpcv import (
    build_synthetic_ff5_mom_factors,
    compute_deflated_sharpe,
    compute_effective_trials,
    compute_ff5_mom_attribution,
    compute_pbo,
)
from cupel.validation.simulator import BacktestResult, run_panel_backtest


class TrialLedger:
    """Lightweight SQLite ledger recording every backtest/CV trial for `N_eff` and DSR."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        if isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._persistent_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:") if str(db_path) == ":memory:" else None
        )
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trials (
                    trial_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    net_sharpe REAL NOT NULL,
                    cagr REAL NOT NULL,
                    max_drawdown REAL NOT NULL,
                    annual_turnover REAL NOT NULL,
                    n_days INTEGER NOT NULL,
                    dates_json TEXT NOT NULL,
                    returns_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()

    def log_trial(
        self,
        model_id: str,
        daily_returns: Sequence[float] | np.ndarray,
        *,
        dates: Sequence[date] | None = None,
        config: dict[str, Any] | None = None,
        net_sharpe: float | None = None,
        cagr: float = 0.0,
        max_drawdown: float = 0.0,
        annual_turnover: float = 0.0,
        trial_id: str | None = None,
    ) -> str:
        """Persist a single backtest or CV trial return series to SQLite."""
        r = np.asarray(daily_returns, dtype=np.float64).reshape(-1)
        r = np.where(np.isfinite(r), r, 0.0)
        tid = trial_id or f"trial-{uuid.uuid4().hex[:12]}"

        if net_sharpe is None:
            r_std = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
            net_sharpe = float((np.mean(r) / r_std) * np.sqrt(252.0)) if r_std > 1e-12 else 0.0

        dates_iso = [d.isoformat() for d in dates] if dates is not None else []
        now_iso = datetime.now(UTC).isoformat()

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO trials (
                    trial_id, created_at, model_id, config_json,
                    net_sharpe, cagr, max_drawdown, annual_turnover,
                    n_days, dates_json, returns_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    now_iso,
                    model_id,
                    json.dumps(config or {}, sort_keys=True, default=str),
                    float(net_sharpe),
                    float(cagr),
                    float(max_drawdown),
                    float(annual_turnover),
                    int(r.size),
                    json.dumps(dates_iso),
                    json.dumps(r.tolist()),
                ),
            )
            conn.commit()
        finally:
            if self._persistent_conn is None:
                conn.close()
        return tid

    def log_backtest(
        self,
        model_id: str,
        result: BacktestResult,
        *,
        config: dict[str, Any] | None = None,
        trial_id: str | None = None,
    ) -> str:
        """Convenience helper to log a `BacktestResult` directly."""
        return self.log_trial(
            model_id=model_id,
            daily_returns=result.daily_returns,
            dates=result.dates,
            config=config,
            net_sharpe=result.net_sharpe,
            cagr=result.cagr,
            max_drawdown=result.max_drawdown,
            annual_turnover=result.annual_turnover,
            trial_id=trial_id,
        )

    def count_trials(self) -> int:
        """Return total number of recorded trials."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) FROM trials").fetchone()
            return int(row[0]) if row else 0
        finally:
            if self._persistent_conn is None:
                conn.close()

    def list_trials(self) -> list[dict[str, Any]]:
        """Return metadata for all logged trials ordered chronologically."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT trial_id, created_at, model_id, config_json,
                       net_sharpe, cagr, max_drawdown, annual_turnover, n_days
                FROM trials
                ORDER BY created_at ASC, trial_id ASC
                """
            ).fetchall()
        finally:
            if self._persistent_conn is None:
                conn.close()

        return [
            {
                "trial_id": str(r[0]),
                "created_at": str(r[1]),
                "model_id": str(r[2]),
                "config": json.loads(r[3]),
                "net_sharpe": float(r[4]),
                "cagr": float(r[5]),
                "max_drawdown": float(r[6]),
                "annual_turnover": float(r[7]),
                "n_days": int(r[8]),
            }
            for r in rows
        ]

    def get_returns_matrix(self) -> np.ndarray:
        """Return `(T, N)` matrix of aligned daily returns across all recorded trials."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT dates_json, returns_json
                FROM trials
                ORDER BY created_at ASC, trial_id ASC
                """
            ).fetchall()
        finally:
            if self._persistent_conn is None:
                conn.close()

        if not rows:
            return np.empty((0, 0), dtype=np.float64)

        parsed: list[tuple[list[str], np.ndarray]] = [
            (json.loads(d_json), np.asarray(json.loads(r_json), dtype=np.float64))
            for d_json, r_json in rows
        ]

        # If all trials have matching date lists aligned to returns, intersect on common dates
        all_have_dates = all(len(ds) == arr.size and len(ds) > 0 for ds, arr in parsed)
        if all_have_dates:
            common_dates = sorted(set.intersection(*(set(ds) for ds, _ in parsed)))
            if len(common_dates) >= 2:
                cols: list[np.ndarray] = []
                for ds, arr in parsed:
                    lookup = dict(zip(ds, arr.tolist(), strict=True))
                    cols.append(np.array([lookup[d] for d in common_dates], dtype=np.float64))
                return np.column_stack(cols)

        # Fallback: align by trailing common length
        min_len = min(arr.size for _, arr in parsed)
        if min_len == 0:
            return np.empty((0, len(parsed)), dtype=np.float64)
        return np.column_stack([arr[-min_len:] for _, arr in parsed])

    def compute_effective_trials(self) -> float:
        """Compute `N_eff` across all trials logged in this ledger."""
        mat = self.get_returns_matrix()
        if mat.size == 0:
            return 1.0
        return compute_effective_trials(mat)

    def compute_dsr(
        self,
        returns: np.ndarray | Sequence[float],
        *,
        sr_benchmark: float = 0.0,
    ) -> float:
        """Compute Deflated Sharpe Ratio using `N_eff` derived from all logged trials."""
        n_eff = self.compute_effective_trials()
        return compute_deflated_sharpe(returns, n_eff, sr_benchmark=sr_benchmark)


def evaluate_hard_gate_1(
    summary: ValidationSummary,
    *,
    min_sharpe: float = 1.0,
    min_dsr: float = 0.95,
    max_pbo: float = 0.10,
    min_ff5_tstat: float = 2.5,
) -> GateCheckResult:
    """Evaluate Hard Gate 1 anti-overfitting promotion criteria on a `ValidationSummary`."""
    failures: list[str] = []
    if summary.net_sharpe < min_sharpe:
        failures.append(f"net_sharpe {summary.net_sharpe:.3f} < {min_sharpe:.3f}")
    if summary.dsr < min_dsr:
        failures.append(f"dsr {summary.dsr:.4f} < {min_dsr:.4f}")
    if summary.pbo > max_pbo:
        failures.append(f"pbo {summary.pbo:.4f} > {max_pbo:.4f}")
    if summary.ff5_alpha_tstat < min_ff5_tstat:
        failures.append(f"ff5_alpha_tstat {summary.ff5_alpha_tstat:.3f} < {min_ff5_tstat:.3f}")

    passed = len(failures) == 0
    details = (
        "All Hard Gate 1 criteria passed."
        if passed
        else "Hard Gate 1 failed: " + "; ".join(failures)
    )
    return GateCheckResult(
        gate_name="hard_gate_1",
        passed=passed,
        metrics={
            "net_sharpe": float(summary.net_sharpe),
            "cagr": float(summary.cagr),
            "max_drawdown": float(summary.max_drawdown),
            "dsr": float(summary.dsr),
            "pbo": float(summary.pbo),
            "n_eff_trials": float(summary.n_eff_trials),
            "ff5_alpha_tstat": float(summary.ff5_alpha_tstat),
            "annual_turnover": float(summary.annual_turnover),
        },
        thresholds={
            "min_sharpe": float(min_sharpe),
            "min_dsr": float(min_dsr),
            "max_pbo": float(max_pbo),
            "min_ff5_tstat": float(min_ff5_tstat),
        },
        details=details,
    )


def _standardize_score_col(preds: pl.DataFrame, raw_col: str) -> pl.DataFrame:
    mean_e = pl.col(raw_col).mean().over("date")
    std_e = pl.col(raw_col).std().over("date")
    return preds.select(["date", "permaticker", raw_col]).with_columns(
        pl.when(std_e.is_not_null() & (std_e > 1e-12))
        .then((pl.col(raw_col) - mean_e) / std_e)
        .otherwise(0.0)
        .alias("score")
    )


def run_phase1_pipeline(
    store: PITStore,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    vault_start_date: date | None = None,
    forward_horizon: int = 5,
    capital_usd: float = 20_000.0,
    top_k: int = 25,
    rebalance_every: int = 5,
    spy_hedge_beta: float = 0.8,
    impact_eta: float = 0.1,
    ledger_path: Path | str | None = None,
    min_train_days: int = 504,
    step_days: int = 126,
    n_estimators: int = 80,
    seed: int = 42,
    min_sharpe: float = 1.0,
    min_dsr: float = 0.95,
    max_pbo: float = 0.10,
    min_ff5_tstat: float = 2.5,
) -> tuple[ValidationSummary, GateCheckResult]:
    """Run full Phase 1 walk-forward GBDT alpha, panel simulation, & Hard Gate 1 validation."""
    raw_prices = store.read_raw_table(TABLE_PRICES)
    resolved_start = start_date if start_date is not None else raw_prices["date"].min()
    resolved_end = end_date if end_date is not None else raw_prices["date"].max()
    assert isinstance(resolved_start, date) and isinstance(resolved_end, date)

    panel = store.build_pit_panel(
        resolved_start,
        resolved_end,
        as_of_date=resolved_end,
        sp500_only=True,
        include_etfs=False,
    )
    all_prices = store.get_prices(resolved_end, start_date=resolved_start)
    spy_prices = (
        all_prices.filter(pl.col("ticker") == HEDGE_TICKER)
        if "ticker" in all_prices.columns
        else None
    )
    if spy_prices is not None and spy_prices.is_empty():
        spy_prices = None

    features = build_cross_sectional_features(panel, forward_horizon=forward_horizon)

    ensemble = WalkForwardGBDTEnsemble(
        model_id="gbdt_ensemble_v1",
        forward_horizon=forward_horizon,
        params=GBDTHyperparameters(
            n_estimators=n_estimators,
            random_state=seed,
        ),
    )
    preds = ensemble.fit_predict_walk_forward(
        features,
        min_train_days=min_train_days,
        step_days=step_days,
        vault_start_date=vault_start_date,
        include_vault=False,
    )

    # Log primary strategy + model/portfolio trial variants to TrialLedger for N_eff, DSR, and PBO
    if ledger_path is None:
        tmp_db = Path(tempfile.mkdtemp(prefix="cupel_trials_")) / "trials.sqlite"
        ledger = TrialLedger(tmp_db)
    else:
        ledger = TrialLedger(ledger_path)

    primary_bt = run_panel_backtest(
        preds,
        panel,
        spy_prices=spy_prices,
        capital_usd=capital_usd,
        top_k=top_k,
        rebalance_every=rebalance_every,
        spy_hedge_beta=spy_hedge_beta,
        impact_eta=impact_eta,
    )
    ledger.log_backtest(
        ensemble.model_id,
        primary_bt,
        config={"variant": "ensemble", "top_k": top_k, "rebalance_every": rebalance_every},
    )

    lgbm_preds = _standardize_score_col(preds, "lgbm_pred")
    xgb_preds = _standardize_score_col(preds, "xgb_pred")
    alt_k_low = max(10, top_k - 10)
    alt_k_high = top_k + 10

    trial_specs: list[tuple[str, pl.DataFrame, int, int]] = [
        ("lgbm_only", lgbm_preds, top_k, rebalance_every),
        ("xgb_only", xgb_preds, top_k, rebalance_every),
        ("ensemble_concentrated", preds, alt_k_low, rebalance_every),
        ("ensemble_broad", preds, alt_k_high, rebalance_every),
        ("ensemble_biweekly", preds, top_k, max(rebalance_every * 2, 10)),
    ]
    for name, p_df, k_val, reb_val in trial_specs:
        bt = run_panel_backtest(
            p_df,
            panel,
            spy_prices=spy_prices,
            capital_usd=capital_usd,
            top_k=k_val,
            rebalance_every=reb_val,
            spy_hedge_beta=spy_hedge_beta,
            impact_eta=impact_eta,
        )
        ledger.log_backtest(
            name,
            bt,
            config={"variant": name, "top_k": k_val, "rebalance_every": reb_val},
        )

    trial_matrix = ledger.get_returns_matrix()
    n_eff = compute_effective_trials(trial_matrix)
    dsr = compute_deflated_sharpe(primary_bt.daily_returns, n_eff)
    pbo = compute_pbo(trial_matrix)

    factors = build_synthetic_ff5_mom_factors(panel, spy_prices=spy_prices)
    attribution = compute_ff5_mom_attribution(primary_bt.daily_results, factors)
    ff5_tstat = float(attribution["alpha_tstat"])

    provisional = ValidationSummary(
        net_sharpe=primary_bt.net_sharpe,
        cagr=primary_bt.cagr,
        max_drawdown=primary_bt.max_drawdown,
        dsr=dsr,
        pbo=pbo,
        n_eff_trials=max(n_eff, 1.0),
        ff5_alpha_tstat=ff5_tstat,
        annual_turnover=max(primary_bt.annual_turnover, 0.0),
        gate_passed=False,
    )
    gate_result = evaluate_hard_gate_1(
        provisional,
        min_sharpe=min_sharpe,
        min_dsr=min_dsr,
        max_pbo=max_pbo,
        min_ff5_tstat=min_ff5_tstat,
    )
    summary = provisional.model_copy(update={"gate_passed": gate_result.passed})
    return summary, gate_result

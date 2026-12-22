"""Phase 1 Automated Test Suite: Cross-Sectional Features, Walk-Forward GBDT, & Anti-Overfitting."""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

from cupel.data import PITStore, generate_synthetic_pit_lake
from cupel.features import (
    EQUITY_FEATURE_COLUMNS,
    build_cross_sectional_features,
    get_feature_columns,
)
from cupel.models import GBDTHyperparameters, WalkForwardGBDTEnsemble
from cupel.schemas import HEDGE_TICKER, AlphaPrediction, ValidationSummary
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
    run_phase1_pipeline,
)


@pytest.fixture(scope="module")
def synthetic_store(tmp_path_factory: pytest.TempPathFactory) -> PITStore:
    lake_dir = tmp_path_factory.mktemp("phase1_pit_lake")
    return generate_synthetic_pit_lake(
        lake_dir, seed=42, n_equities=60, start_year=2013, end_year=2025
    )


@pytest.fixture(scope="module")
def synthetic_panel(synthetic_store: PITStore) -> pl.DataFrame:
    return synthetic_store.build_pit_panel(
        date(2013, 1, 1),
        date(2025, 12, 31),
        as_of_date=date(2025, 12, 31),
        sp500_only=True,
        include_etfs=False,
    )


@pytest.fixture(scope="module")
def synthetic_spy(synthetic_store: PITStore) -> pl.DataFrame:
    prices = synthetic_store.get_prices(date(2025, 12, 31), start_date=date(2013, 1, 1))
    return prices.filter(pl.col("ticker") == HEDGE_TICKER)


def test_feature_zero_leakage_and_scaling(synthetic_panel: pl.DataFrame) -> None:
    """Perturbing data after `cutoff` must leave all features at `date <= cutoff` identical."""
    sub_panel = synthetic_panel.filter(
        (pl.col("date") >= date(2018, 1, 1)) & (pl.col("date") <= date(2021, 12, 31))
    )
    cutoff = date(2020, 6, 30)

    feats_before = build_cross_sectional_features(sub_panel, forward_horizon=5)
    feature_cols = get_feature_columns(feats_before)
    assert set(EQUITY_FEATURE_COLUMNS).issubset(set(feature_cols))
    assert any(c.startswith("macro_") for c in feature_cols)

    # Corrupt every price, volume, fundamental, and macro value strictly after cutoff
    rng = np.random.default_rng(12345)
    after_mask = pl.col("date") > cutoff
    rand_px = pl.Series("rp", rng.uniform(5.0, 5000.0, size=sub_panel.height))
    rand_vol = pl.Series("rv", rng.uniform(1e4, 1e9, size=sub_panel.height))
    rand_rev = pl.Series("rr", rng.uniform(1e6, 1e12, size=sub_panel.height))
    rand_m = pl.Series("rm", rng.uniform(-500.0, 500.0, size=sub_panel.height))

    corrupt_exprs: list[pl.Expr] = [
        pl.when(after_mask).then(rand_px).otherwise(pl.col("closeadj")).alias("closeadj"),
        pl.when(after_mask).then(rand_px).otherwise(pl.col("close")).alias("close"),
        pl.when(after_mask).then(rand_vol).otherwise(pl.col("volume")).alias("volume"),
        pl.when(after_mask).then(rand_rev).otherwise(pl.col("revenue")).alias("revenue"),
        pl.when(after_mask).then(rand_rev).otherwise(pl.col("netinc")).alias("netinc"),
        pl.when(after_mask).then(rand_rev).otherwise(pl.col("fcf")).alias("fcf"),
    ]
    for mcol in [c for c in sub_panel.columns if c.startswith("macro_")]:
        corrupt_exprs.append(
            pl.when(after_mask).then(rand_m).otherwise(pl.col(mcol)).alias(mcol)
        )

    perturbed_panel = sub_panel.with_columns(corrupt_exprs)
    feats_after = build_cross_sectional_features(perturbed_panel, forward_horizon=5)

    compare_cols = ["date", "permaticker", "vol_20d", *feature_cols]
    before_le = feats_before.filter(pl.col("date") <= cutoff).select(compare_cols)
    after_le = feats_after.filter(pl.col("date") <= cutoff).select(compare_cols)
    assert before_le.equals(after_le), "Future perturbation leaked into features at date <= cutoff!"

    # Verify Gauss-Rank +/-3 sigma clipping bounds & sector neutralization on equity features
    for col in EQUITY_FEATURE_COLUMNS:
        non_null = feats_before[col].drop_nulls()
        assert non_null.len() > 0
        assert float(non_null.min()) >= -3.0 - 1e-9
        assert float(non_null.max()) <= 3.0 + 1e-9

    # Check sector neutralization on a fully warmed-up date
    sample_date = date(2020, 3, 16)
    sec_means = (
        feats_before.filter(pl.col("date") == sample_date)
        .group_by("sector")
        .agg(
            [
                pl.col("mom_63d").count().alias("cnt"),
                pl.col("mom_63d").mean().alias("sec_mean"),
            ]
        )
        .filter(pl.col("cnt") >= 2)
    )
    assert sec_means.height > 0
    assert float(sec_means["sec_mean"].abs().max()) < 0.05

    # Verify forward return target strictly spans [t+1, t+1+H] on a full-history equity
    long_perms = (
        sub_panel.group_by("permaticker")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") > 400)
        .sort("permaticker")
    )
    one_perm = int(long_perms["permaticker"].item(0))
    p_one = sub_panel.filter(pl.col("permaticker") == one_perm).sort("date")
    f_one = feats_before.filter(pl.col("permaticker") == one_perm).sort("date")
    idx = 300
    expected_fwd = float(p_one["closeadj"][idx + 6] / p_one["closeadj"][idx + 1] - 1.0)
    assert float(f_one["fwd_ret"][idx]) == pytest.approx(expected_fwd, rel=1e-9)


def test_walk_forward_gbdt_and_vault_holdout(
    synthetic_panel: pl.DataFrame,
    synthetic_spy: pl.DataFrame,
) -> None:
    """Walk-forward GBDT learns positive OOS IC on the 12y PIT lake & supports Vault holdout."""
    t0 = time.perf_counter()
    features = build_cross_sectional_features(synthetic_panel, forward_horizon=5)
    vault_cutoff = date(2024, 1, 1)

    model = WalkForwardGBDTEnsemble(
        model_id="gbdt_test_v1",
        forward_horizon=5,
        params=GBDTHyperparameters(n_estimators=60, learning_rate=0.05, random_state=42),
    )
    oos_preds = model.fit_predict_walk_forward(
        features,
        min_train_days=504,
        step_days=252,
        vault_start_date=vault_cutoff,
        include_vault=False,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"Walk-forward GBDT too slow: {elapsed:.2f}s"

    # Vault strictly excluded from research OOS predictions
    assert oos_preds["date"].max() < vault_cutoff
    assert oos_preds["score"].is_finite().all()
    assert oos_preds["expected_return"].is_finite().all()
    assert (oos_preds["vol_20d"] >= 0.0).all()

    # Feature importance attribution sums to 1.0 and is non-empty
    imp = model.feature_importances_
    assert len(imp) == len(get_feature_columns(features))
    assert sum(imp.values()) == pytest.approx(1.0, abs=1e-6)
    imp_df = model.get_feature_importance_df()
    assert imp_df.height == len(imp)

    # Positive out-of-sample cross-sectional Spearman IC on synthetic factor signal
    joined = oos_preds.join(
        features.select(["date", "permaticker", "target", "fwd_ret"]),
        on=["date", "permaticker"],
        how="inner",
    ).filter(pl.col("target").is_not_null() & pl.col("target").is_finite())

    daily_ics: list[float] = []
    for _, grp in joined.group_by("date", maintain_order=True):
        if grp.height >= 15:
            ic, _ = stats.spearmanr(grp["score"].to_numpy(), grp["target"].to_numpy())
            if np.isfinite(ic):
                daily_ics.append(float(ic))
    mean_ic = float(np.mean(daily_ics))
    ic_tstat = mean_ic / (float(np.std(daily_ics, ddof=1)) / np.sqrt(len(daily_ics)))
    assert mean_ic > 0.01, f"Expected positive OOS IC on synthetic signal, got {mean_ic:.4f}"
    assert ic_tstat > 2.5, f"Expected statistically significant OOS IC t-stat, got {ic_tstat:.2f}"

    # Verify AlphaPrediction Pydantic contract on a date slice
    last_research_date = oos_preds["date"].max()
    last_slice = features.filter(pl.col("date") == last_research_date)
    signals = model.predict_signals(last_slice)
    assert len(signals) == last_slice.height
    assert all(isinstance(s, AlphaPrediction) for s in signals)

    # Vault OOS holdout (fit strictly < vault_cutoff - purge, predict >= vault_cutoff)
    vault_preds = model.evaluate_vault(features, vault_start_date=vault_cutoff)
    assert vault_preds["date"].min() >= vault_cutoff
    assert vault_preds["is_vault"].all()
    assert vault_preds["score"].is_finite().all()

    # Simulator cost sensitivity check (impact_eta > 0 lowers final equity vs impact_eta == 0)
    bt_zero_imp = run_panel_backtest(
        oos_preds,
        synthetic_panel,
        spy_prices=synthetic_spy,
        capital_usd=20_000.0,
        top_k=25,
        rebalance_every=5,
        spy_hedge_beta=0.8,
        impact_eta=0.0,
    )
    bt_with_imp = run_panel_backtest(
        oos_preds,
        synthetic_panel,
        spy_prices=synthetic_spy,
        capital_usd=20_000.0,
        top_k=25,
        rebalance_every=5,
        spy_hedge_beta=0.8,
        impact_eta=0.1,
    )
    assert bt_with_imp.total_commission_usd > 0.0
    assert bt_with_imp.total_impact_usd > 0.0
    assert bt_with_imp.total_hedge_drag_usd > 0.0
    assert bt_with_imp.final_equity < bt_zero_imp.final_equity
    assert np.isfinite(bt_with_imp.net_sharpe) and bt_with_imp.annual_turnover > 0.0


def test_cpcv_purge_and_embargo_invariants() -> None:
    """No train date may overlap test, lie within purge_days before test, or embargo_days after."""
    n_days = 300
    n_assets = 8
    start = date(2020, 1, 1)
    # Build business-day calendar
    dates: list[date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    panel = pl.DataFrame(
        {
            "date": np.repeat(dates, n_assets),
            "permaticker": np.tile(np.arange(1, n_assets + 1), n_days),
        }
    )

    purge_days = 10
    embargo_days = 10
    cv = CombinatorialPurgedCV(
        n_splits=6, n_test_splits=2, purge_days=purge_days, embargo_days=embargo_days
    )
    assert cv.get_n_splits() == 15

    date_to_pos = {d: idx for idx, d in enumerate(dates)}
    row_dates = panel["date"].to_list()

    split_count = 0
    for tr_idx, te_idx in cv.split(panel):
        split_count += 1
        assert tr_idx.size > 0 and te_idx.size > 0
        assert np.intersect1d(tr_idx, te_idx).size == 0

        tr_dates = {row_dates[i] for i in tr_idx}
        te_dates = {row_dates[i] for i in te_idx}
        assert tr_dates.isdisjoint(te_dates)

        tr_pos = np.array(sorted(date_to_pos[d] for d in tr_dates), dtype=np.int64)
        te_pos = np.array(sorted(date_to_pos[d] for d in te_dates), dtype=np.int64)

        # Check every (train, test) date pair obeys strict purge before and embargo after
        diff = te_pos[None, :] - tr_pos[:, None]  # >0 means train before test; <0 means train after
        before_gaps = diff[diff > 0]
        after_gaps = -diff[diff < 0]
        if before_gaps.size > 0:
            assert int(before_gaps.min()) > purge_days
        if after_gaps.size > 0:
            assert int(after_gaps.min()) > embargo_days

    assert split_count == 15


def test_dsr_effective_trials_and_pbo() -> None:
    """Verify N_eff <= N for correlated trials, DSR monotonicity, and PBO noise vs signal."""
    rng = np.random.default_rng(77)
    t_len = 1000
    n_trials = 20

    # 1. Correlated trials: common latent factor + small noise -> N_eff strictly < N
    common = rng.normal(0.0, 0.01, size=(t_len, 1))
    corr_mat = common + 0.002 * rng.normal(0.0, 1.0, size=(t_len, n_trials))
    n_eff_corr = compute_effective_trials(corr_mat)
    assert 1.0 <= n_eff_corr < float(n_trials)
    assert n_eff_corr < 3.0  # highly correlated cluster collapses near 1-2 effective trials

    # Identical trials collapse exactly to N_eff == 1.0
    ident_mat = np.repeat(common, n_trials, axis=1)
    assert compute_effective_trials(ident_mat) == pytest.approx(1.0, abs=1e-6)

    # Independent trials have N_eff much closer to raw N
    indep_mat = rng.normal(0.0, 0.01, size=(t_len, n_trials))
    n_eff_indep = compute_effective_trials(indep_mat)
    assert n_eff_corr < n_eff_indep <= float(n_trials)

    # 2. DSR behaves monotonically with Sharpe and effective trial count
    strong_ret = rng.normal(0.0015, 0.01, size=1500)
    weak_ret = rng.normal(0.0001, 0.01, size=1500)
    dsr_strong_low_n = compute_deflated_sharpe(strong_ret, n_eff_trials=5.0)
    dsr_strong_high_n = compute_deflated_sharpe(strong_ret, n_eff_trials=500.0)
    dsr_weak = compute_deflated_sharpe(weak_ret, n_eff_trials=10.0)

    assert 0.95 < dsr_strong_low_n <= 1.0
    assert dsr_strong_high_n < dsr_strong_low_n
    assert dsr_weak < 0.50

    # 3. PBO: pure noise matrices have high PBO (~0.50); strong signal matrix has near-zero PBO
    noise_pbos = [
        compute_pbo(rng.normal(0.0, 0.01, size=(600, 16)), n_subsets=12) for _ in range(5)
    ]
    mean_pbo_noise = float(np.mean(noise_pbos))
    assert mean_pbo_noise > 0.35, f"Expected high PBO for pure noise, got {mean_pbo_noise:.3f}"

    signal_trials = rng.normal(0.0, 0.01, size=(600, 16))
    signal_trials[:, 0] = rng.normal(0.0025, 0.008, size=600)  # genuine persistent alpha
    pbo_signal = compute_pbo(signal_trials, n_subsets=12)
    assert pbo_signal < 0.05, f"Expected low PBO for strong signal, got {pbo_signal:.3f}"


def test_ff5_mom_attribution_and_proxy_factors(
    synthetic_panel: pl.DataFrame,
    synthetic_spy: pl.DataFrame,
) -> None:
    """FF5 + Momentum OLS/HAC regression recovers known alpha & betas accurately."""
    rng = np.random.default_rng(2026)
    t_len = 1200
    factor_names = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "MOM"]
    f_mat = rng.normal(0.0, 0.01, size=(t_len, len(factor_names)))
    true_betas = np.array([0.25, -0.15, 0.30, 0.20, -0.10, 0.35])
    true_alpha_daily = 0.0008  # ~20% annualized alpha
    eps = rng.normal(0.0, 0.005, size=t_len)
    strat_with_alpha = true_alpha_daily + f_mat @ true_betas + eps
    strat_zero_alpha = f_mat @ true_betas + eps

    start = date(2020, 1, 1)
    dates = [start + timedelta(days=i) for i in range(t_len)]
    factors_df = pl.DataFrame(
        {"date": dates, **{name: f_mat[:, i] for i, name in enumerate(factor_names)}, "RF": 0.0}
    )
    strat_df = pl.DataFrame({"date": dates, "net_return": strat_with_alpha})

    res = compute_ff5_mom_attribution(strat_df, factors_df)
    assert res["alpha_daily"] == pytest.approx(true_alpha_daily, abs=0.0004)
    assert res["alpha_annualized"] == pytest.approx(true_alpha_daily * 252.0, abs=0.10)
    assert res["alpha_tstat"] > 3.5
    assert res["alpha_pvalue"] < 0.001
    for name, tb in zip(factor_names, true_betas, strict=True):
        assert res["betas"][name] == pytest.approx(tb, abs=0.08)

    res_zero = compute_ff5_mom_attribution(
        pl.DataFrame({"date": dates, "net_return": strat_zero_alpha}),
        factors_df,
    )
    assert abs(res_zero["alpha_tstat"]) < 2.5

    # Synthetic proxy factors builder on real Phase 0 panel
    proxy_factors = build_synthetic_ff5_mom_factors(synthetic_panel, spy_prices=synthetic_spy)
    assert set(["date", "Mkt_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]).issubset(
        set(proxy_factors.columns)
    )
    assert proxy_factors.height > 2000
    for col in ("Mkt_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"):
        assert proxy_factors[col].is_finite().all()


def test_trial_ledger_and_hard_gate_1_boundaries(tmp_path: Path) -> None:
    """Test SQLite TrialLedger persistence/N_eff/DSR and Hard Gate 1 pass/fail boundaries."""
    db_path = tmp_path / "ledger" / "trials.sqlite"
    ledger = TrialLedger(db_path)

    rng = np.random.default_rng(11)
    t_len = 500
    dates = [date(2022, 1, 1) + timedelta(days=i) for i in range(t_len)]
    base = rng.normal(0.0008, 0.008, size=t_len)

    for idx in range(5):
        r = base + 0.002 * rng.normal(0.0, 1.0, size=t_len)
        ledger.log_trial(
            model_id=f"model_{idx}",
            daily_returns=r,
            dates=dates,
            config={"idx": idx},
        )

    # Re-open from disk to confirm SQLite persistence
    reopened = TrialLedger(db_path)
    assert reopened.count_trials() == 5
    assert len(reopened.list_trials()) == 5
    mat = reopened.get_returns_matrix()
    assert mat.shape == (t_len, 5)

    n_eff = reopened.compute_effective_trials()
    assert 1.0 <= n_eff < 5.0
    dsr = reopened.compute_dsr(base)
    assert 0.0 <= dsr <= 1.0

    # Hard Gate 1 pass case
    passing = ValidationSummary(
        net_sharpe=1.35,
        cagr=0.18,
        max_drawdown=-0.07,
        dsr=0.98,
        pbo=0.04,
        n_eff_trials=4.2,
        ff5_alpha_tstat=3.10,
        annual_turnover=2.4,
        gate_passed=True,
    )
    gate_ok = evaluate_hard_gate_1(passing)
    assert gate_ok.passed is True
    assert gate_ok.gate_name == "hard_gate_1"

    # Single-criterion boundary failures
    for field_name, bad_val in (
        ("net_sharpe", 0.99),
        ("dsr", 0.94),
        ("pbo", 0.11),
        ("ff5_alpha_tstat", 2.49),
    ):
        failing = passing.model_copy(update={field_name: bad_val})
        res = evaluate_hard_gate_1(failing)
        assert res.passed is False
        assert field_name in res.details


def test_phase1_pipeline_end_to_end(synthetic_store: PITStore, tmp_path: Path) -> None:
    """End-to-end Phase 1 pipeline executes cleanly on the 12y synthetic PIT lake."""
    ledger_db = tmp_path / "phase1_trials.sqlite"
    summary, gate = run_phase1_pipeline(
        synthetic_store,
        vault_start_date=date(2024, 1, 1),
        forward_horizon=5,
        capital_usd=20_000.0,
        top_k=25,
        rebalance_every=5,
        spy_hedge_beta=0.8,
        impact_eta=0.1,
        ledger_path=ledger_db,
        min_train_days=504,
        step_days=252,
        n_estimators=60,
        seed=42,
    )
    assert isinstance(summary, ValidationSummary)
    assert gate.gate_name == "hard_gate_1"
    assert summary.gate_passed == gate.passed
    assert np.isfinite(summary.net_sharpe)
    assert np.isfinite(summary.cagr)
    assert summary.max_drawdown <= 0.0
    assert 0.0 <= summary.dsr <= 1.0
    assert 0.0 <= summary.pbo <= 1.0
    assert summary.n_eff_trials >= 1.0
    assert np.isfinite(summary.ff5_alpha_tstat)
    assert summary.annual_turnover > 0.0
    ledger = TrialLedger(ledger_db)
    assert ledger.count_trials() >= 5
    variants = {row["config"].get("variant") for row in ledger.list_trials()}
    assert "ensemble_optimizer" in variants
    assert "lgbm_only" in variants
    assert "xgb_only" in variants
    assert "ensemble_alt_seed" in variants
    assert gate.metrics["cpcv_purge_days"] >= 6.0
    assert gate.metrics["cpcv_embargo_days"] >= 21.0
    assert gate.thresholds["min_sharpe"] == 1.0
    assert gate.thresholds["min_dsr"] == 0.95
    assert gate.thresholds["max_pbo"] == 0.10
    assert gate.thresholds["min_ff5_tstat"] == 2.5
    # Synthetic lake is not expected to clear Hard Gate 1.
    assert gate.passed is False
    assert summary.gate_passed is False

"""Phase 2 Test Suite: Portfolio Optimization, Risk/Kill-Switch Supervisor & IBKR Execution."""

from __future__ import annotations

import builtins
import math
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from cupel.config import CupelSettings
from cupel.execution import (
    IBKR_GATEWAY_LIVE_PORT,
    IBKR_GATEWAY_PAPER_PORT,
    ExecutionReconciler,
    IBKRConfig,
    IBKRProAdapter,
    PaperBrokerAdapter,
    evaluate_hard_gate_2,
    ibkr_pro_tiered_commission,
)
from cupel.portfolio import (
    DEFAULT_HEDGE_PERMATICKER,
    KillSwitchLevel,
    RiskSupervisor,
    apply_no_trade_bands,
    optimize_portfolio,
)
from cupel.schemas import (
    HEDGE_TICKER,
    AlphaPrediction,
    FillRecord,
    OrderIntent,
    PortfolioWeight,
)

SECTORS = (
    "Technology",
    "Healthcare",
    "Financials",
    "Industrials",
    "Consumer",
    "Energy",
    "Utilities",
    "Materials",
)


def _make_synthetic_universe(
    n_equities: int = 50,
    n_days: int = 252,
    seed: int = 42,
    concentrate_top_sector: bool = False,
) -> tuple[list[AlphaPrediction], pl.DataFrame, dict[str, str], dict[str, float]]:
    """Build deterministic alpha predictions, correlated daily returns, sector map, and prices."""
    rng = np.random.default_rng(seed)
    as_of = date(2025, 3, 14)

    spy_ret = rng.normal(0.0003, 0.010, size=n_days)
    sector_factors = {s: rng.normal(0.0, 0.006, size=n_days) for s in SECTORS}

    predictions: list[AlphaPrediction] = []
    returns_cols: dict[str, np.ndarray] = {HEDGE_TICKER: spy_ret}
    sector_map: dict[str, str] = {}
    prices: dict[str, float] = {HEDGE_TICKER: 520.0}

    for i in range(n_equities):
        perm = 100_000 + i
        ticker = f"EQ{i:03d}"
        if concentrate_top_sector and i < 15:
            sector = "Technology"
        else:
            sector = SECTORS[i % len(SECTORS)]

        beta = float(rng.uniform(0.75, 1.35))
        idio = rng.normal(0.0, 0.011, size=n_days)
        stock_ret = beta * spy_ret + 0.4 * sector_factors[sector] + idio
        returns_cols[ticker] = stock_ret

        # Descending alpha score so early indices have strongest alpha
        score = float(2.5 - 0.08 * i)
        expected_ret = float(0.030 - 0.0007 * i)
        vol_20d = float(np.std(stock_ret[-20:]) * math.sqrt(252.0))

        predictions.append(
            AlphaPrediction(
                date=as_of,
                permaticker=perm,
                ticker=ticker,
                score=score,
                expected_return=expected_ret,
                vol_20d=vol_20d,
                sector=sector,
                model_id="lgbm_phase2_test",
            )
        )
        sector_map[ticker] = sector
        prices[ticker] = round(float(rng.uniform(35.0, 280.0)), 2)

    returns_df = pl.DataFrame(returns_cols)
    return predictions, returns_df, sector_map, prices


# ===========================================================================
# 1. Portfolio Optimizer & No-Trade Band Tests
# ===========================================================================


def test_optimizer_enforces_stage1_constraints_and_spy_hedge() -> None:
    """Optimizer must enforce 15-35 names, <=5% single, <=20% sector, <=1.5x gross, SPY hedge."""
    settings = CupelSettings()
    preds, returns_df, sector_map, _ = _make_synthetic_universe(
        n_equities=50, seed=11, concentrate_top_sector=True
    )

    weights = optimize_portfolio(
        preds,
        returns_df,
        settings=settings,
        target_net_beta=0.30,
        risk_aversion=2.0,
    )

    hedge_weights = [w for w in weights if w.is_hedge]
    equity_weights = [w for w in weights if not w.is_hedge and abs(w.target_weight) > 1e-9]

    assert len(hedge_weights) == 1
    spy_w = hedge_weights[0]
    assert spy_w.ticker == HEDGE_TICKER
    assert spy_w.permaticker == DEFAULT_HEDGE_PERMATICKER
    assert spy_w.target_weight < 0.0
    assert spy_w.side == "short"

    # Position count mandate: 15-35 long equity names
    assert settings.min_positions <= len(equity_weights) <= settings.max_positions
    assert all(w.side == "long" and w.target_weight > 0.0 for w in equity_weights)

    # Single-name <= 5%
    max_single = max(w.target_weight for w in equity_weights)
    assert max_single <= settings.max_single_weight + 1e-6

    # Sector <= 20% even when top 15 alpha names are all Technology
    sector_totals: dict[str, float] = {}
    for w in equity_weights:
        sec = sector_map[w.ticker]
        sector_totals[sec] = sector_totals.get(sec, 0.0) + w.target_weight
    assert max(sector_totals.values()) <= settings.max_sector_weight + 1e-6

    # Total gross leverage (long + |SPY hedge|) <= 1.50x
    gross = sum(abs(w.target_weight) for w in weights)
    assert gross <= settings.max_gross_leverage + 1e-6
    assert gross > 0.90

    # Verify net portfolio beta matches target_net_beta (~0.30)
    spy_ret = returns_df[HEDGE_TICKER].to_numpy()
    spy_var = float(np.var(spy_ret, ddof=0))
    net_beta = spy_w.target_weight
    for w in equity_weights:
        r = returns_df[w.ticker].to_numpy()
        beta_i = float(np.cov(r, spy_ret, ddof=0)[0, 1] / spy_var)
        net_beta += w.target_weight * beta_i
    assert abs(net_beta - 0.30) < 0.08


def test_optimizer_market_neutral_beta_zero_and_gross_cap(tmp_path: Path) -> None:
    """Market-neutral mode (target_net_beta=0.0) must still honor gross <= 1.50x."""
    settings = CupelSettings()
    preds, returns_df, sector_map, _ = _make_synthetic_universe(n_equities=40, seed=21)
    unit_betas = {p.ticker: 1.0 for p in preds}

    weights = optimize_portfolio(
        preds,
        returns_df,
        settings=settings,
        asset_betas=unit_betas,
        target_net_beta=0.0,
    )

    eq_sum = sum(w.target_weight for w in weights if not w.is_hedge)
    spy_w = next(w for w in weights if w.is_hedge)
    gross = sum(abs(w.target_weight) for w in weights)

    assert abs(eq_sum + spy_w.target_weight) < 1e-4
    assert gross <= settings.max_gross_leverage + 1e-6
    assert eq_sum <= 0.7501

    # RiskSupervisor agrees this portfolio is valid
    supervisor = RiskSupervisor(settings=settings, state_path=tmp_path / "mn_test.sqlite")
    res = supervisor.check_pre_trade(weights, sector_map=sector_map)
    assert res.approved is True
    assert res.violations == []


def test_optimizer_rejects_insufficient_universe() -> None:
    settings = CupelSettings(min_positions=15, max_positions=35)
    preds, returns_df, _, _ = _make_synthetic_universe(n_equities=10, seed=3)
    with pytest.raises(ValueError, match="min_positions=15"):
        optimize_portfolio(preds, returns_df, settings=settings)


def test_no_trade_bands_reduce_turnover() -> None:
    """No-trade band filter suppresses sub-50bps changes while passing larger moves."""
    as_of = date(2025, 3, 14)
    current = {
        "AAPL": 0.040,
        "MSFT": 0.040,
        "NVDA": 0.030,
        "SPY": -0.500,
    }
    targets = [
        PortfolioWeight(date=as_of, permaticker=1, ticker="AAPL", target_weight=0.043, side="long"),
        PortfolioWeight(date=as_of, permaticker=2, ticker="MSFT", target_weight=0.037, side="long"),
        PortfolioWeight(date=as_of, permaticker=3, ticker="NVDA", target_weight=0.045, side="long"),
        PortfolioWeight(
            date=as_of,
            permaticker=DEFAULT_HEDGE_PERMATICKER,
            ticker="SPY",
            target_weight=-0.504,
            side="short",
            is_hedge=True,
        ),
    ]

    banded = apply_no_trade_bands(current, targets, band_bps=50.0)
    by_ticker = {w.ticker: w.target_weight for w in banded}

    # AAPL (+30 bps), MSFT (-30 bps), SPY (-40 bps) are inside 50 bps band -> unchanged
    assert by_ticker["AAPL"] == pytest.approx(0.040)
    assert by_ticker["MSFT"] == pytest.approx(0.040)
    assert by_ticker["SPY"] == pytest.approx(-0.500)
    # NVDA (+150 bps) exceeds 50 bps band -> updated to target
    assert by_ticker["NVDA"] == pytest.approx(0.045)

    raw_turnover = sum(abs(t.target_weight - current[t.ticker]) for t in targets)
    banded_turnover = sum(abs(by_ticker[t.ticker] - current[t.ticker]) for t in targets)
    assert banded_turnover < raw_turnover
    assert banded_turnover == pytest.approx(0.015)


# ===========================================================================
# 2. Risk Supervisor & Kill-Switch State Machine + Crash Persistence Tests
# ===========================================================================


def _make_valid_weights(n: int = 20, single_w: float = 0.045, spy_w: float = -0.50) -> tuple[
    list[PortfolioWeight], dict[str, str]
]:
    as_of = date(2025, 3, 14)
    weights: list[PortfolioWeight] = []
    sector_map: dict[str, str] = {}
    for i in range(n):
        ticker = f"EQ{i:03d}"
        sector = SECTORS[i % len(SECTORS)]
        weights.append(
            PortfolioWeight(
                date=as_of,
                permaticker=100_000 + i,
                ticker=ticker,
                target_weight=single_w,
                side="long",
                is_hedge=False,
            )
        )
        sector_map[ticker] = sector
    weights.append(
        PortfolioWeight(
            date=as_of,
            permaticker=DEFAULT_HEDGE_PERMATICKER,
            ticker=HEDGE_TICKER,
            target_weight=spy_w,
            side="short" if spy_w < 0 else "flat",
            is_hedge=True,
        )
    )
    return weights, sector_map


def test_risk_supervisor_pre_trade_limit_checks(tmp_path: Path) -> None:
    """Pre-trade checks must enforce single-name, sector, gross leverage, and position counts."""
    settings = CupelSettings()
    sup = RiskSupervisor(settings=settings, state_path=tmp_path / "risk.sqlite", initial_nav=20_000)

    valid_w, sector_map = _make_valid_weights(n=20, single_w=0.045, spy_w=-0.50)
    ok = sup.check_pre_trade(valid_w, sector_map=sector_map)
    assert ok.approved is True
    assert ok.kill_switch_level == "none"

    # Breach single-name (> 0.05)
    bad_single = list(valid_w)
    bad_single[0] = bad_single[0].model_copy(update={"target_weight": 0.07})
    res_single = sup.check_pre_trade(bad_single, sector_map=sector_map)
    assert res_single.approved is False
    assert any("Single-name weight" in v for v in res_single.violations)

    # Breach sector (> 0.20)
    single_sector_map = {k: "Technology" for k in sector_map}
    res_sec = sup.check_pre_trade(valid_w, sector_map=single_sector_map)
    assert res_sec.approved is False
    assert any("Sector weight" in v for v in res_sec.violations)

    # Breach gross leverage (> 1.50)
    bad_gross = list(valid_w)
    bad_gross[-1] = bad_gross[-1].model_copy(update={"target_weight": -0.80})
    res_gross = sup.check_pre_trade(bad_gross, sector_map=sector_map)
    assert res_gross.approved is False
    assert any("Gross leverage" in v for v in res_gross.violations)

    # Breach min_positions (< 15)
    too_few, few_sectors = _make_valid_weights(n=10, single_w=0.04, spy_w=-0.10)
    res_few = sup.check_pre_trade(too_few, sector_map=few_sectors)
    assert res_few.approved is False
    assert any("min_positions" in v for v in res_few.violations)


@pytest.mark.parametrize("filename", ["risk_state.sqlite", "risk_state.json"])
def test_kill_switch_escalation_persistence_and_manual_reset(
    tmp_path: Path, filename: str
) -> None:
    """Test -2% daily halt, -8% soft de-risk, -12% hard flatten, restart durability, and reset."""
    state_path = tmp_path / filename
    settings = CupelSettings(capital_usd=20_000.0)
    weights, sector_map = _make_valid_weights(n=20, single_w=0.045, spy_w=-0.50)

    # 1. Start at $20,000, rise to HWM = $25,000
    sup = RiskSupervisor(settings=settings, state_path=state_path, initial_nav=20_000.0)
    assert sup.update_portfolio_state(25_000.0, daily_pnl_pct=0.01) == KillSwitchLevel.NORMAL
    assert sup.high_water_mark == pytest.approx(25_000.0)

    # 2. Daily PnL -2.5% -> DAILY_HALT (level=1, schema="daily_kill")
    lvl = sup.update_portfolio_state(24_375.0, daily_pnl_pct=-0.025)
    assert lvl == KillSwitchLevel.DAILY_HALT
    # New entries blocked when current_weights empty
    halt_check = sup.check_pre_trade(weights, sector_map=sector_map, current_weights={})
    assert halt_check.approved is False
    assert halt_check.kill_switch_level == "daily_kill"
    # Existing weights frozen or trimmed are approved
    halted_w = sup.apply_kill_switch(weights, current_weights={})
    assert all(w.target_weight == 0.0 and w.side == "flat" for w in halted_w)
    assert sup.check_pre_trade(halted_w, sector_map=sector_map, current_weights={}).approved is True

    # 3. Crash / process restart: fresh instance MUST remain in DAILY_HALT with HWM=25k
    sup_restarted = RiskSupervisor(settings=settings, state_path=state_path, initial_nav=25_000.0)
    assert sup_restarted.level == KillSwitchLevel.DAILY_HALT
    assert sup_restarted.high_water_mark == pytest.approx(25_000.0)
    # Even a positive daily tick cannot auto-clear an active kill switch
    assert sup_restarted.update_portfolio_state(24_900.0, daily_pnl_pct=0.02) == (
        KillSwitchLevel.DAILY_HALT
    )

    # 4. Soft drawdown -8.5% from $25,000 HWM ($22,875) -> SOFT_DERISK (50% scale)
    lvl_soft = sup_restarted.update_portfolio_state(22_875.0, daily_pnl_pct=-0.01)
    assert lvl_soft == KillSwitchLevel.SOFT_DERISK
    # Full unscaled portfolio (gross=1.40 > 0.75) rejected
    unscaled_res = sup_restarted.check_pre_trade(weights, sector_map=sector_map)
    assert unscaled_res.approved is False
    assert unscaled_res.kill_switch_level == "soft"
    # 50%-scaled portfolio approved
    scaled_w = sup_restarted.apply_kill_switch(weights)
    for orig, scaled in zip(weights, scaled_w, strict=True):
        assert scaled.target_weight == pytest.approx(orig.target_weight * 0.5, abs=1e-6)
    scaled_res = sup_restarted.check_pre_trade(scaled_w, sector_map=sector_map)
    assert scaled_res.approved is True
    assert scaled_res.kill_switch_level == "soft"

    # 5. Hard drawdown -12.5% from $25,000 HWM ($21,875) -> HARD_FLATTEN
    lvl_hard = sup_restarted.update_portfolio_state(21_875.0, daily_pnl_pct=-0.04)
    assert lvl_hard == KillSwitchLevel.HARD_FLATTEN
    # Restart again -> must STILL be HARD_FLATTEN
    sup_hard = RiskSupervisor(settings=settings, state_path=state_path)
    assert sup_hard.level == KillSwitchLevel.HARD_FLATTEN
    assert sup_hard.check_pre_trade(scaled_w, sector_map=sector_map).approved is False

    flat_w = sup_hard.apply_kill_switch(weights)
    assert all(w.target_weight == 0.0 and w.side == "flat" for w in flat_w)
    flat_res = sup_hard.check_pre_trade(flat_w, sector_map=sector_map)
    assert flat_res.approved is True
    assert flat_res.kill_switch_level == "hard"
    assert flat_res.gross_leverage == 0.0

    # 6. Manual operator reset requires non-empty audit note
    with pytest.raises(ValueError, match="operator_note"):
        sup_hard.reset_kill_switch("   ")

    sup_hard.reset_kill_switch(
        "Risk committee reviewed regime shift and approved restart",
        new_high_water_mark=21_875.0,
    )
    assert sup_hard.level == KillSwitchLevel.NORMAL
    assert sup_hard.high_water_mark == pytest.approx(21_875.0)

    # Verify reset persisted across restart and audit trail recorded all transitions
    sup_after_reset = RiskSupervisor(settings=settings, state_path=state_path)
    assert sup_after_reset.level == KillSwitchLevel.NORMAL
    audit = sup_after_reset.get_audit_log()
    actions = [entry["action"] for entry in audit]
    assert actions == ["escalate", "escalate", "escalate", "operator_reset"]
    assert "Risk committee" in audit[-1]["note"]


# ===========================================================================
# 3. Paper Broker, IBKR Commission, Reconciler, Hard Gate 2 & IBKR Adapter
# ===========================================================================


def test_ibkr_pro_tiered_commission_math() -> None:
    """Verify exact IBKR Pro Tiered formula: max($0.35, $0.0035 * shares)."""
    assert ibkr_pro_tiered_commission(0.0) == 0.0
    assert ibkr_pro_tiered_commission(0.5) == pytest.approx(0.35)
    assert ibkr_pro_tiered_commission(50.0) == pytest.approx(0.35)
    assert ibkr_pro_tiered_commission(100.0) == pytest.approx(0.35)
    assert ibkr_pro_tiered_commission(200.0) == pytest.approx(0.70)
    assert ibkr_pro_tiered_commission(1000.0) == pytest.approx(3.50)
    assert ibkr_pro_tiered_commission(-250.0) == pytest.approx(0.875)


def test_paper_broker_and_reconciler_end_to_end_cycle(tmp_path: Path) -> None:
    """Full end-to-end rebalance: optimize -> risk check -> reconcile -> paper fills -> flatten."""
    settings = CupelSettings(capital_usd=20_000.0)
    preds, returns_df, sector_map, prices = _make_synthetic_universe(n_equities=45, seed=77)
    permaticker_map = {p.ticker: p.permaticker for p in preds}
    permaticker_map[HEDGE_TICKER] = DEFAULT_HEDGE_PERMATICKER

    target_weights = optimize_portfolio(
        preds,
        returns_df,
        settings=settings,
        target_net_beta=0.30,
    )

    ledger_db = tmp_path / "paper_fills.sqlite"
    broker = PaperBrokerAdapter(
        initial_cash=20_000.0,
        ledger_path=ledger_db,
        market_prices=prices,
        half_spread_bps=2.0,
        spy_half_spread_bps=0.5,
        impact_coeff_bps=10.0,
    )
    broker.connect()
    assert broker.connected is True

    supervisor = RiskSupervisor(
        settings=settings,
        state_path=tmp_path / "risk_exec.sqlite",
        initial_nav=20_000.0,
    )
    reconciler = ExecutionReconciler(
        broker=broker,
        risk_supervisor=supervisor,
        band_bps=50.0,
        min_notional_usd=100.0,
        limit_collar_bps=50.0,
        broker_name="paper_ibkr",
    )

    # Cycle 1: Initial deployment from $20k cash
    res1 = reconciler.rebalance(
        target_weights,
        prices,
        sector_map=sector_map,
        permaticker_map=permaticker_map,
    )
    assert res1.risk_check.approved is True
    assert len(res1.orders) >= settings.min_positions + 1
    assert len(res1.fills) == len(res1.orders)
    assert all(f.status == "filled" for f in res1.fills)
    assert res1.total_commission_usd > 0.0
    # Verify fractional shares are supported and SPY short hedge was executed
    positions = broker.get_positions()
    assert positions[HEDGE_TICKER] < 0.0
    assert any(abs(q - round(q)) > 1e-4 for q in positions.values())

    # Verify SQLite fill ledger persisted all fills on disk
    with sqlite3.connect(ledger_db) as conn:
        db_count = conn.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
    assert db_count == len(res1.fills)
    assert len(broker.get_fill_history()) == len(res1.fills)

    # Cycle 2: Tiny valid weight drift (< 50 bps band) -> ZERO trades, ZERO commission drag
    nudged_weights = [
        w.model_copy(update={"target_weight": round(max(w.target_weight - 0.001, 0.001), 6)})
        if not w.is_hedge
        else w
        for w in target_weights
    ]
    res2 = reconciler.rebalance(
        nudged_weights,
        prices,
        sector_map=sector_map,
        permaticker_map=permaticker_map,
    )
    assert res2.risk_check.approved is True
    assert res2.orders == []
    assert res2.fills == []
    assert res2.total_commission_usd == 0.0

    # Cycle 3: Severe -15% drawdown shock triggers HARD_FLATTEN and liquidates everything
    crashed_prices = {
        k: (v * 1.15 if k == HEDGE_TICKER else v * 0.80) for k, v in prices.items()
    }
    broker.set_market_prices(crashed_prices)
    assert broker.get_account_nav() < 20_000.0 * (1.0 + settings.hard_dd_pct)

    res3 = reconciler.rebalance(
        target_weights,
        crashed_prices,
        sector_map=sector_map,
        permaticker_map=permaticker_map,
    )
    assert res3.risk_check.approved is True
    assert res3.risk_check.kill_switch_level == "hard"
    assert len(res3.fills) > 0
    assert broker.get_positions() == {}

    broker.disconnect()
    assert broker.connected is False
    broker.close()


def test_hard_gate_2_slippage_parity_pass_and_fail() -> None:
    """Hard Gate 2 must pass within +-15% of expected slippage and fail outside."""
    now = datetime(2025, 3, 14, 15, 0, tzinfo=UTC)
    fills = [
        FillRecord(
            fill_id="f1",
            order_id="o1",
            filled_at=now,
            permaticker=1001,
            ticker="AAPL",
            side="buy",
            quantity=10.0,
            fill_price=200.0,
            commission_usd=0.35,
            slippage_bps=3.2,
            broker="paper_ibkr",
            status="filled",
        ),
        FillRecord(
            fill_id="f2",
            order_id="o2",
            filled_at=now,
            permaticker=200001,
            ticker="SPY",
            side="sell",
            quantity=5.0,
            fill_price=500.0,
            commission_usd=0.35,
            slippage_bps=1.0,
            broker="paper_ibkr",
            status="filled",
        ),
    ]
    # Notional-weighted realized slippage = (2000*3.2 + 2500*1.0) / 4500 = 1.9778 bps
    weighted_realized = (2000.0 * 3.2 + 2500.0 * 1.0) / 4500.0

    # Pass case: expected 2.0 bps -> relative dev ~1.1% <= 15%
    gate_pass = evaluate_hard_gate_2(fills, expected_slippage_bps=2.0, tolerance_pct=0.15)
    assert gate_pass.passed is True
    assert gate_pass.metrics["realized_slippage_bps"] == pytest.approx(weighted_realized, abs=1e-4)
    assert gate_pass.metrics["relative_deviation_pct"] < 0.05

    # Pass case with per-ticker expected slippage map
    gate_map_pass = evaluate_hard_gate_2(
        fills,
        expected_slippage_bps={"AAPL": 3.0, "SPY": 1.0},
        tolerance_pct=0.15,
    )
    assert gate_map_pass.passed is True

    # Fail case: expected 1.2 bps -> realized 1.98 bps is +65% above expected (> 15%)
    gate_fail_high = evaluate_hard_gate_2(fills, expected_slippage_bps=1.2, tolerance_pct=0.15)
    assert gate_fail_high.passed is False
    assert gate_fail_high.metrics["relative_deviation_pct"] > 0.15

    # Fail case: empty fills
    gate_empty = evaluate_hard_gate_2([], expected_slippage_bps=2.0, tolerance_pct=0.15)
    assert gate_empty.passed is False


def test_ibkr_pro_adapter_construction_specs_and_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IBKRProAdapter must construct without ib_async, handle paper/live parity, and reconnect."""
    # Paper vs Live parity port resolution
    paper_adapter = IBKRProAdapter(mode="paper", host="127.0.0.1", client_id=7)
    live_adapter = IBKRProAdapter(config=IBKRConfig(mode="live", host="127.0.0.1", client_id=8))
    assert paper_adapter.port == IBKR_GATEWAY_PAPER_PORT == 4002
    assert live_adapter.port == IBKR_GATEWAY_LIVE_PORT == 4001
    assert paper_adapter.config.broker_label == "ibkr_paper"
    assert live_adapter.config.broker_label == "ibkr_live"

    # Contract & Order spec construction (whole-share Adaptive limit vs fractional limit)
    assert paper_adapter.build_contract_spec("aapl") == {
        "symbol": "AAPL",
        "secType": "STK",
        "exchange": "SMART",
        "currency": "USD",
    }

    whole_intent = OrderIntent(
        order_id="ord-whole",
        date=date(2025, 3, 14),
        permaticker=1001,
        ticker="AAPL",
        side="buy",
        quantity=10.0,
        target_weight=0.04,
        order_type="limit",
        limit_price=200.5,
    )
    whole_spec = paper_adapter.build_order_spec(whole_intent)
    assert whole_spec["orderType"] == "LMT"
    assert whole_spec["isFractional"] is False
    assert whole_spec["algoStrategy"] == "Adaptive"
    assert whole_spec["algoParams"] == {"adaptivePriority": "Normal"}

    frac_intent = whole_intent.model_copy(update={"order_id": "ord-frac", "quantity": 3.4567})
    frac_spec = paper_adapter.build_order_spec(frac_intent)
    assert frac_spec["totalQuantity"] == pytest.approx(3.4567)
    assert frac_spec["isFractional"] is True
    assert "algoStrategy" not in frac_spec

    # Graceful error when ib_async is absent during connect()
    real_import = builtins.__import__

    def _block_ib_async(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "ib_async":
            raise ModuleNotFoundError("No module named 'ib_async'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ib_async)
    with pytest.raises(RuntimeError, match="ib_async"):
        paper_adapter.connect()
    monkeypatch.undo()

    # Reconnect watchdog + account/positions/cancel flow with injected fake IB client
    class _FakeIB:
        def __init__(self) -> None:
            self.attempts = 0
            self.connected = False
            self.cancelled = False

        def isConnected(self) -> bool:
            return self.connected

        def connect(self, host: str, port: int, **kwargs: Any) -> None:
            self.attempts += 1
            if self.attempts < 2:
                raise OSError("transient gateway hiccup")
            self.connected = True

        def disconnect(self) -> None:
            self.connected = False

        def accountSummary(self) -> list[Any]:
            return [SimpleNamespace(tag="NetLiquidation", currency="USD", value="21500.25")]

        def positions(self) -> list[Any]:
            return [
                SimpleNamespace(contract=SimpleNamespace(symbol="AAPL"), position=12.5),
                SimpleNamespace(contract=SimpleNamespace(symbol="SPY"), position=-10.0),
            ]

        def openTrades(self) -> list[Any]:
            return [object(), object()]

        def reqGlobalCancel(self) -> None:
            self.cancelled = True

    fake_ib = _FakeIB()
    sleeps: list[float] = []
    watchdog_adapter = IBKRProAdapter(
        config=IBKRConfig(mode="paper", max_reconnect_attempts=3, reconnect_backoff_sec=0.5),
        ib_client=fake_ib,
        sleep_fn=sleeps.append,
    )
    assert watchdog_adapter.get_account_nav() == pytest.approx(21_500.25)
    assert fake_ib.attempts == 2
    assert sleeps == [0.5]
    assert watchdog_adapter.get_positions() == {"AAPL": 12.5, "SPY": -10.0}
    assert watchdog_adapter.cancel_all() == 2
    assert fake_ib.cancelled is True
    watchdog_adapter.disconnect()
    assert watchdog_adapter.is_connected is False

"""Regression tests for PIT identity, ingest contracts, gates, OMS, and risk wiring."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cupel.api import create_app
from cupel.cli import app as cli_app
from cupel.config import CupelSettings
from cupel.data import PITStore, generate_synthetic_pit_lake
from cupel.execution import IBKRConfig, PaperBrokerAdapter
from cupel.execution.reconciler import ExecutionReconciler
from cupel.portfolio import RiskSupervisor, optimize_portfolio
from cupel.portfolio.risk import KillSwitchLevel
from cupel.schemas import HEDGE_TICKER, TABLE_PRICES, AlphaPrediction, OrderIntent, PortfolioWeight
from cupel.signals import blend_orthogonal_signals
from cupel.signals.dl_vol import TemporalVolForecaster
from cupel.signals.geospatial import map_track_b_geo_to_equities
from cupel.validation.simulator import expected_backtest_slippage_bps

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


def _optimizer_universe(
    n_equities: int = 15,
    n_days: int = 252,
    seed: int = 7,
) -> tuple[list[AlphaPrediction], pl.DataFrame]:
    rng = np.random.default_rng(seed)
    as_of = date(2025, 3, 14)
    spy_ret = rng.normal(0.0003, 0.010, size=n_days)
    returns_cols: dict[str, np.ndarray] = {HEDGE_TICKER: spy_ret}
    predictions: list[AlphaPrediction] = []
    for i in range(n_equities):
        sector = SECTORS[i % len(SECTORS)]
        beta = float(rng.uniform(0.80, 1.20))
        stock_ret = beta * spy_ret + rng.normal(0.0, 0.010, size=n_days)
        ticker = f"EQ{i:03d}"
        returns_cols[ticker] = stock_ret
        predictions.append(
            AlphaPrediction(
                date=as_of,
                permaticker=100_000 + i,
                ticker=ticker,
                score=float(2.0 - 0.05 * i),
                expected_return=float(0.02 - 0.0004 * i),
                vol_20d=float(np.std(stock_ret[-20:]) * math.sqrt(252.0)),
                sector=sector,
                model_id="regression",
            )
        )
    return predictions, pl.DataFrame(returns_cols)


def test_paper_broker_restores_positions_from_fill_ledger(tmp_path: Path) -> None:
    ledger = tmp_path / "fills.sqlite"
    broker = PaperBrokerAdapter(
        initial_cash=20_000.0,
        ledger_path=ledger,
        market_prices={"AAPL": 100.0},
    )
    broker.connect()
    broker.submit_orders(
        [
            OrderIntent(
                order_id="buy-1",
                date=date(2025, 1, 2),
                permaticker=1001,
                ticker="AAPL",
                side="buy",
                quantity=10.0,
                target_weight=0.05,
            )
        ]
    )
    cash_after = broker.cash_usd
    positions_after = broker.get_positions()
    broker.close()

    restored = PaperBrokerAdapter(
        initial_cash=20_000.0,
        ledger_path=ledger,
        market_prices={"AAPL": 100.0},
    )
    assert restored.get_positions() == positions_after
    assert restored.cash_usd == pytest.approx(cash_after)
    restored.close()


def test_omitted_sector_map_rejects_equity_book(tmp_path: Path) -> None:
    supervisor = RiskSupervisor(state_path=tmp_path / "risk.sqlite", initial_nav=20_000.0)
    weights = [
        PortfolioWeight(
            date=date(2025, 1, 2),
            permaticker=1000 + i,
            ticker=f"T{i:02d}",
            target_weight=0.04,
            side="long",
        )
        for i in range(20)
    ]
    result = supervisor.check_pre_trade(weights, sector_map=None)
    assert result.approved is False
    assert any("sector_map" in item for item in result.violations)


def test_daily_kill_uses_prior_nav_when_sod_omitted(tmp_path: Path) -> None:
    supervisor = RiskSupervisor(state_path=tmp_path / "risk.sqlite", initial_nav=20_000.0)
    supervisor.update_portfolio_state(20_000.0)
    level = supervisor.update_portfolio_state(19_000.0)
    assert level == KillSwitchLevel.DAILY_HALT


def test_gate2_backtest_cost_differs_from_paper_formula() -> None:
    paper = 2.0 + 10.0 * (10.0 / 2_000_000.0) ** 0.5
    backtest = expected_backtest_slippage_bps(
        quantity=10.0,
        price=100.0,
        adv_dollar=50_000_000.0,
        daily_vol=0.02,
    )
    assert backtest != pytest.approx(paper)


def test_blend_ranks_change_when_nlp_present() -> None:
    d1 = date(2024, 6, 3)
    rng = np.random.default_rng(1)
    tickers = [f"T{i:02d}" for i in range(20)]
    base = pl.DataFrame(
        {
            "date": [d1] * 20,
            "ticker": tickers,
            "permaticker": list(range(1, 21)),
            "score": rng.normal(size=20),
        }
    )
    nlp = pl.DataFrame({"date": [d1] * 20, "ticker": tickers, "score": rng.normal(size=20)})
    geo = pl.DataFrame({"date": [d1] * 20, "ticker": tickers, "score": rng.normal(size=20)})
    blended = blend_orthogonal_signals(
        base, nlp_scores=nlp, geo_scores=geo, vol_throttle=0.5
    )
    base_rank = base.sort("score", descending=True)["ticker"].to_list()
    blend_rank = blended.sort("blended_score", descending=True)["ticker"].to_list()
    assert base_rank != blend_rank
    assert blended["exposure_throttle"].to_list() == [0.5] * 20
    # A date-level throttle must not be what changes ranks.
    unthrottled = blend_orthogonal_signals(base, nlp_scores=nlp, geo_scores=geo, vol_throttle=1.0)
    assert unthrottled.sort("ticker")["blended_score"].to_list() == pytest.approx(
        blended.sort("ticker")["blended_score"].to_list()
    )


def test_track_b_geo_maps_onto_equity_sectors() -> None:
    geo = pl.DataFrame(
        {
            "date": [date(2024, 6, 3), date(2024, 6, 3)],
            "ticker": ["GLD", "EZA"],
            "score": [1.2, -0.4],
        }
    )
    panel = pl.DataFrame(
        {
            "date": [date(2024, 6, 3), date(2024, 6, 3)],
            "ticker": ["EQEN01", "EQFI02"],
            "sector": ["Energy", "Financials"],
        }
    )
    mapped = map_track_b_geo_to_equities(geo, panel)
    assert set(mapped["ticker"].to_list()) == {"EQEN01", "EQFI02"}


def test_ibkr_config_reads_host_and_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IBKR_HOST", "10.0.0.9")
    monkeypatch.setenv("IBKR_PORT", "7497")
    cfg = IBKRConfig()
    assert cfg.host == "10.0.0.9"
    assert cfg.port == 7497


def test_fifteen_names_at_five_percent_cannot_exceed_cap() -> None:
    settings = CupelSettings()
    preds, returns_df = _optimizer_universe(n_equities=15)
    weights = optimize_portfolio(
        preds,
        returns_df,
        settings=settings,
        target_positions=15,
    )
    equity = [w for w in weights if not w.is_hedge and abs(w.target_weight) > 1e-9]
    long_gross = sum(w.target_weight for w in equity)
    assert len(equity) == 15
    assert max(w.target_weight for w in equity) <= settings.max_single_weight + 1e-6
    assert long_gross <= 15 * settings.max_single_weight + 1e-6
    assert hasattr(optimize_portfolio, "last_solver_success")
    assert isinstance(optimize_portfolio.last_solver_success, bool)


def test_vol_expanding_fit_differs_from_full_sample(tmp_path: Path) -> None:
    store = generate_synthetic_pit_lake(
        tmp_path / "lake", seed=3, n_equities=20, start_year=2020, end_year=2022
    )
    spy = store.read_raw_table(TABLE_PRICES).filter(pl.col("ticker") == "SPY")
    cutoff = date(2021, 6, 30)
    pit = TemporalVolForecaster(backend="har_quantile", random_state=1)
    pit.fit(spy, as_of_date=cutoff)
    pit_pred = pit.predict(spy, as_of_date=cutoff).filter(pl.col("date") == cutoff)
    full = TemporalVolForecaster(backend="har_quantile", random_state=1)
    full.fit(spy, as_of_date=date(2022, 12, 30))
    full_pred = full.predict(spy.filter(pl.col("date") <= cutoff), as_of_date=cutoff).filter(
        pl.col("date") == cutoff
    )
    assert pit_pred.height == 1 and full_pred.height == 1
    assert pit_pred["horizon_21d_q50"].item() != pytest.approx(
        full_pred["horizon_21d_q50"].item(), abs=1e-12
    )


def test_portal_kill_switch_updates_supervisor(tmp_path: Path) -> None:
    settings = CupelSettings(data_dir=tmp_path / "pit", artifacts_dir=tmp_path / "artifacts")
    settings.ensure_dirs()
    client = TestClient(create_app(settings=settings))
    resp = client.post(
        "/v1/risk/kill-switch",
        json={"level": "hard", "reason": "operator flatten", "triggered_by": "test"},
    )
    assert resp.status_code == 200
    supervisor = RiskSupervisor(
        settings=settings,
        state_path=settings.artifacts_dir / "risk_supervisor_state.sqlite",
    )
    assert supervisor.level == KillSwitchLevel.HARD_FLATTEN

    book = [
        PortfolioWeight(
            date=date(2025, 1, 2),
            permaticker=1000 + i,
            ticker=f"EQ{i:02d}",
            target_weight=0.04,
            side="long",
        )
        for i in range(15)
    ]
    book.append(
        PortfolioWeight(
            date=date(2025, 1, 2),
            permaticker=200001,
            ticker="SPY",
            target_weight=-0.20,
            side="short",
            is_hedge=True,
        )
    )
    sector_map = {f"EQ{i:02d}": SECTORS[i % len(SECTORS)] for i in range(15)}
    prices = {f"EQ{i:02d}": 50.0 for i in range(15)}
    prices["SPY"] = 400.0
    broker = PaperBrokerAdapter(initial_cash=20_000.0, market_prices=prices)
    broker.connect()
    reconciler = ExecutionReconciler(broker, supervisor)
    flattened = reconciler.rebalance(book, prices, sector_map=sector_map)
    assert flattened.risk_check.kill_switch_level == "hard"
    assert flattened.fills == []
    assert broker.get_positions() == {}
    assert all(abs(w.target_weight) <= 1e-12 for w in flattened.effective_weights)
    broker.close()


def test_cli_fixture_ingest_sharadar_and_alfred(tmp_path: Path) -> None:
    data_dir = tmp_path / "lake"
    sep = pl.DataFrame(
        {
            "permaticker": [1001],
            "ticker": ["AAPL"],
            "date": ["2024-01-02"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.5],
            "close": [10.5],
            "volume": [1000.0],
            "closeadj": [10.5],
            "closeunadj": [10.5],
        }
    )
    sfp = sep.with_columns(
        [pl.lit(200001).alias("permaticker"), pl.lit("SPY").alias("ticker")]
    )
    sep_path = tmp_path / "SEP.csv"
    sfp_path = tmp_path / "SFP.csv"
    sep.write_csv(sep_path)
    sfp.write_csv(sfp_path)
    alfred_path = tmp_path / "cpi.json"
    alfred_path.write_text(
        json.dumps(
            {
                "observations": [
                    {
                        "date": "2024-01-01",
                        "value": "300.1",
                        "realtime_start": "2024-02-13",
                        "realtime_end": "9999-12-31",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    sep_res = runner.invoke(
        cli_app,
        ["ingest-sharadar", "--table", "SEP", "--path", str(sep_path), "--data-dir", str(data_dir)],
    )
    assert sep_res.exit_code == 0, sep_res.output
    sfp_res = runner.invoke(
        cli_app,
        ["ingest-sharadar", "--table", "SFP", "--path", str(sfp_path), "--data-dir", str(data_dir)],
    )
    assert sfp_res.exit_code == 0, sfp_res.output
    alfred_res = runner.invoke(
        cli_app,
        [
            "ingest-alfred",
            "--path",
            str(alfred_path),
            "--series",
            "CPIAUCSL",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert alfred_res.exit_code == 0, alfred_res.output
    store = PITStore(data_dir)
    prices = store.read_raw_table(TABLE_PRICES)
    assert set(prices["ticker"].to_list()) == {"AAPL", "SPY"}
    macro = store.read_raw_table("macro")
    assert macro.height >= 1
    assert "CPIAUCSL" in macro["series_id"].to_list()

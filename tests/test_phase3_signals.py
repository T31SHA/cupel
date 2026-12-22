"""Phase 3 Automated Test Suite: Alternative Data NLP, Temporal Vol Forecaster & Track B Geo ML."""

from __future__ import annotations

import io
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest

from cupel.data import (
    MARKET_TZ,
    decision_timestamp_utc,
    generate_synthetic_pit_lake,
    next_trading_day_open_utc,
)
from cupel.schemas import HEDGE_TICKER, TABLE_TICKERS, TRACK_B_ETFS, AlphaPrediction
from cupel.signals import (
    REGIME_THROTTLES,
    REGIONS,
    Filing8KExtractor,
    FinBERTScorer,
    KnowledgeCutoffViolationError,
    NasaPowerClient,
    TemporalVolForecaster,
    blend_orthogonal_signals,
    build_geospatial_alpha_signals,
    build_pit_nlp_features,
    evaluate_hard_gate_3,
    generate_synthetic_climate_grid,
    to_alpha_predictions,
)


def _ipc_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_ipc(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def spy_prices_df(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    lake_dir: Path = tmp_path_factory.mktemp("phase3_vol_lake")
    store = generate_synthetic_pit_lake(
        lake_dir, seed=42, n_equities=20, start_year=2013, end_year=2025
    )
    tickers = store.read_raw_table(TABLE_TICKERS)
    spy_perm = int(tickers.filter(pl.col("ticker") == HEDGE_TICKER)["permaticker"].item())
    return store.get_prices(
        date(2025, 12, 31), start_date=date(2013, 1, 1), permatickers=[spy_perm]
    )


# ---------------------------------------------------------------------------
# 1. NLP: Knowledge-Cutoff Guard, FinBERT Lexicon Scorer & Strict T+1 PIT
# ---------------------------------------------------------------------------


def test_llm_knowledge_cutoff_guard() -> None:
    """Pre-cutoff & on-cutoff 8-K filings raise KnowledgeCutoffViolationError; post-cutoff pass."""
    calls: list[str] = []

    def _mock_llm(text: str) -> dict[str, Any]:
        calls.append(text)
        return {
            "item_code": "2.02",
            "event_type": "earnings_release",
            "sentiment": 0.65,
            "confidence": 0.90,
            "guidance_direction": "raised",
        }

    cutoff = date(2024, 6, 30)
    extractor = Filing8KExtractor(
        model_cutoff_date=cutoff,
        model_id="llm-2024-06",
        llm_callable=_mock_llm,
    )

    # Pre-cutoff filing: must raise BEFORE invoking the LLM callable
    with pytest.raises(KnowledgeCutoffViolationError) as exc_info:
        extractor.extract(
            ticker="AAPL",
            text="Item 2.02: Company beat expectations and raised full-year guidance.",
            filing_time=datetime(2024, 5, 2, 16, 30, tzinfo=MARKET_TZ),
        )
    assert exc_info.value.model_id == "llm-2024-06"
    assert len(calls) == 0

    # On-cutoff available_time (2024-06-28 filed -> available Mon 2024-07-01 passes,
    # whereas 2024-06-27 filed -> available Fri 2024-06-28 <= 2024-06-30 raises)
    with pytest.raises(KnowledgeCutoffViolationError):
        extractor.extract(
            ticker="AAPL",
            text="Item 2.02: Strong quarter.",
            filing_time=date(2024, 6, 27),
        )
    assert len(calls) == 0

    # Post-cutoff filing: succeeds and invokes LLM callable cleanly
    ev = extractor.extract(
        ticker="AAPL",
        permaticker=100001,
        text="Item 2.02: Record revenue, beat consensus, raised full-year guidance.",
        filing_time=datetime(2024, 8, 1, 16, 30, tzinfo=MARKET_TZ),
    )
    assert len(calls) == 1
    assert ev.ticker == "AAPL"
    assert ev.item_code == "2.02"
    assert ev.guidance_direction == "raised"
    assert ev.sentiment == pytest.approx(0.65)
    assert ev.available_time == next_trading_day_open_utc(date(2024, 8, 1))
    assert ev.available_time > datetime(2024, 6, 30, 23, 59, 59, tzinfo=UTC)


def test_finbert_lexicon_scorer_behavior_and_bounds() -> None:
    """Offline lexicon scorer separates bullish vs bearish headlines, handles negation & bounds."""
    scorer = FinBERTScorer(backend="lexicon")

    bull = scorer.score(
        "Acme Corp beats expectations with record revenue, margin expansion, and raised guidance."
    )
    bear = scorer.score(
        "Beta Inc missed estimates, cut guidance, and disclosed material weakness and restatement."
    )
    neutral = scorer.score("Board scheduled the annual shareholder meeting for Tuesday.")
    negated = scorer.score("Company failed to beat expectations and is not profitable.")
    empty = scorer.score("   ")

    assert -1.0 <= bear.polarity < -0.4
    assert 0.4 < bull.polarity <= 1.0
    assert abs(neutral.polarity) < 0.05
    assert negated.polarity < 0.0
    assert empty.polarity == 0.0 and empty.confidence == 0.0

    for res in (bull, bear, neutral, negated):
        assert -1.0 <= res.polarity <= 1.0
        assert 0.0 <= res.confidence <= 1.0
        assert res.backend == "lexicon"

    assert bull.label == "positive"
    assert bear.label == "negative"
    assert neutral.label == "neutral"

    batch = scorer.score_batch(["Strong growth and upgraded outlook", "Bankruptcy warning"])
    assert len(batch) == 2
    assert batch[0].polarity > 0.0 and batch[1].polarity < 0.0


def test_nlp_t_plus_1_pit_visibility_and_rolling_features() -> None:
    """8-K filings enforce T+1 visibility and build_pit_nlp_features hides future events."""
    extractor = Filing8KExtractor()

    # Friday after-hours filing -> available Monday 09:30 ET (strict T+1 trading day open)
    fri_filing = date(2025, 3, 7)  # Friday
    mon_open = next_trading_day_open_utc(fri_filing)
    assert mon_open.astimezone(MARKET_TZ).date() == date(2025, 3, 10)

    filings = [
        {
            "permaticker": 100001,
            "ticker": "EQTE01",
            "filing_time": date(2025, 2, 24),  # Available Tue Feb 25 (in 21d on Mar 7, not in 5d)
            "text": "Item 2.02: Solid growth and beat estimates.",
        },
        {
            "permaticker": 100001,
            "ticker": "EQTE01",
            "filing_time": datetime(2025, 3, 7, 16, 15, tzinfo=MARKET_TZ),  # Available Mon Mar 10
            "text": (
                "Item 4.02: Non-reliance restatement due to material weakness "
                "and lowered guidance."
            ),
        },
        {
            "permaticker": 100002,
            "ticker": "EQFI02",
            "filing_time": date(2025, 3, 4),  # Available Wed Mar 5 (in both 5d & 21d on Mar 7)
            "text": "Item 2.02: Record earnings and raised full-year guidance.",
        },
    ]
    events_df = extractor.extract_batch(filings)
    assert events_df.height == 3
    assert (events_df["available_time"] > events_df["event_time"]).all()

    # On Friday March 7 (16:00 ET close): the Friday 16:15 ET restatement MUST be invisible!
    feats_fri = build_pit_nlp_features(events_df, date(2025, 3, 7))
    eq1_fri = feats_fri.filter(pl.col("ticker") == "EQTE01").row(0, named=True)
    assert eq1_fri["nlp_event_count_5d"] == 0
    assert eq1_fri["nlp_event_count_21d"] == 1
    assert eq1_fri["nlp_sent_21d"] > 0.0
    assert eq1_fri["nlp_guidance_net_21d"] == 0.0

    eq2_fri = feats_fri.filter(pl.col("ticker") == "EQFI02").row(0, named=True)
    assert eq2_fri["nlp_event_count_5d"] == 1
    assert eq2_fri["nlp_sent_5d"] > 0.3
    assert eq2_fri["nlp_guidance_net_21d"] == 1.0

    # On Monday March 10 (16:00 ET close): the Friday 8-K restatement IS now visible!
    feats_mon = build_pit_nlp_features(events_df, date(2025, 3, 10))
    eq1_mon = feats_mon.filter(pl.col("ticker") == "EQTE01").row(0, named=True)
    assert eq1_mon["nlp_event_count_5d"] == 1
    assert eq1_mon["nlp_event_count_21d"] == 2
    assert eq1_mon["nlp_sent_5d"] < -0.4
    assert eq1_mon["nlp_guidance_net_21d"] == -1.0

    # Future corruption check: corrupting post-Mar 7 events leaves Mar 7 features bit-identical
    cutoff_ts = decision_timestamp_utc(date(2025, 3, 7))
    corrupt_events = events_df.with_columns(
        pl.when(pl.col("available_time") > cutoff_ts)
        .then(pl.lit(0.99))
        .otherwise(pl.col("sentiment"))
        .alias("sentiment")
    )
    feats_fri_after = build_pit_nlp_features(corrupt_events, date(2025, 3, 7))
    assert _ipc_bytes(feats_fri) == _ipc_bytes(feats_fri_after)


# ---------------------------------------------------------------------------
# 2. TemporalVolForecaster: Quantile Monotonicity, Stress Regime & PIT
# ---------------------------------------------------------------------------


def test_temporal_vol_forecaster_quantiles_and_stress_throttle(
    spy_prices_df: pl.DataFrame,
) -> None:
    """Forecasts satisfy 0 < q10 <= q50 <= q90 and throttle exposure to 0.50 during 2020 stress."""
    forecaster = TemporalVolForecaster(backend="har_quantile", random_state=42)
    forecaster.fit(spy_prices_df, as_of_date=date(2023, 12, 31))

    preds = forecaster.predict(spy_prices_df, as_of_date=date(2025, 12, 31))
    assert preds.height == spy_prices_df.height

    # Strict quantile monotonicity across every single date & both horizons
    assert (preds["horizon_5d_q10"] > 0.0).all()
    assert (preds["horizon_5d_q10"] <= preds["horizon_5d_q50"]).all()
    assert (preds["horizon_5d_q50"] <= preds["horizon_5d_q90"]).all()
    assert (preds["horizon_21d_q10"] > 0.0).all()
    assert (preds["horizon_21d_q10"] <= preds["horizon_21d_q50"]).all()
    assert (preds["horizon_21d_q50"] <= preds["horizon_21d_q90"]).all()

    # Valid regime / throttle mapping
    for row in preds.iter_rows(named=True):
        assert row["exposure_throttle"] == REGIME_THROTTLES[row["regime"]]

    # Synthetic SPY has a 2020 March-April COVID volatility shock (daily vol 0.028 -> ~44% ann.)
    covid_preds = preds.filter(
        (pl.col("date") >= date(2020, 3, 15)) & (pl.col("date") <= date(2020, 4, 30))
    )
    assert covid_preds.height > 20
    stress_rows = covid_preds.filter(pl.col("regime") == "STRESS")
    assert stress_rows.height > 0
    assert (stress_rows["exposure_throttle"] == 0.50).all()

    # Calm period (e.g. 2017) should predominantly be LOW_VOL / NORMAL with higher throttle
    calm_preds = preds.filter(
        (pl.col("date") >= date(2017, 1, 1)) & (pl.col("date") <= date(2017, 12, 31))
    )
    assert calm_preds["exposure_throttle"].mean() > 0.80
    assert covid_preds["horizon_5d_q50"].mean() > calm_preds["horizon_5d_q50"].mean()

    # Latest forecast helper returns validated VolForecast model
    latest = forecaster.predict_latest(spy_prices_df, as_of_date=date(2024, 6, 28))
    assert latest.date <= date(2024, 6, 28)
    assert latest.horizon_5d_q10 <= latest.horizon_5d_q50 <= latest.horizon_5d_q90

    # PIT invariance: corrupting prices after cutoff leaves predictions <= cutoff bit-identical
    cutoff = date(2021, 6, 30)
    preds_before = forecaster.predict(spy_prices_df, as_of_date=cutoff)
    corrupt_spy = spy_prices_df.with_columns(
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("closeadj") * 5.0)
        .otherwise(pl.col("closeadj"))
        .alias("closeadj")
    )
    preds_after = forecaster.predict(corrupt_spy, as_of_date=cutoff)
    assert _ipc_bytes(preds_before) == _ipc_bytes(preds_after)


# ---------------------------------------------------------------------------
# 3. Track B Geospatial: Regions, NASA POWER Client & Strict PIT Signals
# ---------------------------------------------------------------------------


def test_geospatial_regions_and_nasa_power_client() -> None:
    """REGIONS covers all TRACK_B_ETFS and NasaPowerClient enforces +3 day publication lag."""
    covered = {t for spec in REGIONS.values() for t in spec.tickers}
    assert set(TRACK_B_ETFS) == covered
    assert set(REGIONS.keys()) == {
        "kenya_rift_valley",
        "sa_highveld",
        "west_africa_belt",
        "brazil_cerrado",
    }

    mock_payload = {
        "properties": {
            "parameter": {
                "PRECTOTCORR": {"20240501": 4.2, "20240502": -999.0},
                "T2M_MAX": {"20240501": 27.5, "20240502": -999.0},
                "ALLSKY_SFC_SW_DWN": {"20240501": 19.1, "20240502": -999.0},
                "GWETTOP": {"20240501": 0.62, "20240502": -999.0},
            }
        }
    }

    captured_params: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=mock_payload)

    transport = httpx.MockTransport(_handler)
    api = NasaPowerClient(publication_lag_days=3)
    with httpx.Client(transport=transport) as http_client:
        df = api.fetch_region(
            "kenya_rift_valley",
            date(2024, 5, 1),
            date(2024, 5, 2),
            client=http_client,
        )

    assert captured_params["community"] == "AG"
    assert "PRECTOTCORR" in captured_params["parameters"]
    assert "GWETTOP" in captured_params["parameters"]
    # 20240502 had all -999.0 fill values so only 20240501 survives
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["region_id"] == "kenya_rift_valley"
    assert row["date"] == date(2024, 5, 1)
    assert row["precip_mm"] == pytest.approx(4.2)
    assert row["available_time"] == row["event_time"] + timedelta(days=3)


@pytest.mark.asyncio
async def test_nasa_power_client_async() -> None:
    """Async NASA POWER client matches sync normalization and publication lag."""
    mock_payload = {
        "properties": {
            "parameter": {
                "PRECTOTCORR": {"20240610": 1.8},
                "T2M_MAX": {"20240610": 31.0},
                "ALLSKY_SFC_SW_DWN": {"20240610": 21.4},
                "GWETTOP": {"20240610": 0.44},
            }
        }
    }
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=mock_payload))
    api = NasaPowerClient(publication_lag_days=3)
    async with httpx.AsyncClient(transport=transport) as async_client:
        df = await api.afetch_region(
            "brazil_cerrado",
            date(2024, 6, 10),
            date(2024, 6, 10),
            client=async_client,
        )
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["available_time"] == row["event_time"] + timedelta(days=3)


def test_geospatial_pit_future_corruption_bit_identical_and_track_b_mapping() -> None:
    """Corrupting climate readings after t leaves signals <= t bit-identical & maps Track B ETFs."""
    climate_df = generate_synthetic_climate_grid(start_year=2018, end_year=2023, seed=42)
    assert (climate_df["available_time"] == climate_df["event_time"] + timedelta(days=3)).all()

    cutoff = date(2021, 6, 30)
    cutoff_ts = decision_timestamp_utc(cutoff)

    signals_before = build_geospatial_alpha_signals(climate_df, as_of_date=cutoff)
    assert signals_before.height > 1000
    assert signals_before["date"].max() <= cutoff
    assert set(signals_before["ticker"].unique().to_list()) == set(TRACK_B_ETFS)

    # Validate AlphaPrediction contract compliance on a slice of emitted signals
    preds = to_alpha_predictions(signals_before.tail(12))
    assert len(preds) == 12
    assert all(isinstance(p, AlphaPrediction) for p in preds)
    assert {p.ticker for p in preds}.issubset(set(TRACK_B_ETFS))

    # Corrupt all climate rows whose available_time > cutoff_ts OR date > cutoff
    rng = np.random.default_rng(777)
    fut_mask = (pl.col("available_time") > cutoff_ts) | (pl.col("date") > cutoff)
    rand_vals = pl.Series("r", rng.uniform(50.0, 500.0, size=climate_df.height))
    climate_corrupt = climate_df.with_columns(
        [
            pl.when(fut_mask).then(rand_vals).otherwise(pl.col("precip_mm")).alias("precip_mm"),
            pl.when(fut_mask).then(rand_vals).otherwise(pl.col("tmax_c")).alias("tmax_c"),
            pl.when(fut_mask)
            .then(pl.lit(0.99))
            .otherwise(pl.col("soil_moisture"))
            .alias("soil_moisture"),
            pl.when(fut_mask).then(pl.lit(0.01)).otherwise(pl.col("ndvi")).alias("ndvi"),
        ]
    )

    signals_after = build_geospatial_alpha_signals(climate_corrupt, as_of_date=cutoff)
    assert _ipc_bytes(signals_before) == _ipc_bytes(signals_after)

    # Even without passing as_of_date, causal rolling guarantees rows with date <= cutoff match
    full_before = build_geospatial_alpha_signals(climate_df).filter(pl.col("date") <= cutoff)
    full_after = build_geospatial_alpha_signals(climate_corrupt).filter(pl.col("date") <= cutoff)
    assert _ipc_bytes(full_before) == _ipc_bytes(full_after)


# ---------------------------------------------------------------------------
# 4. Orthogonal Signal Combiner & Hard Gate 3 Boundary Tests
# ---------------------------------------------------------------------------


def test_blend_orthogonal_signals_and_vol_throttling() -> None:
    """Combiner orthogonalizes aux signals, preserves missing coverage, and applies vol throttle."""
    d1, d2 = date(2024, 3, 1), date(2024, 3, 4)
    tickers = ["AAPL", "MSFT", "NVDA", "EZA", "DBA", "GLD"]
    base_rows = []
    for dt in (d1, d2):
        for idx, sym in enumerate(tickers):
            base_rows.append(
                {
                    "date": dt,
                    "permaticker": 100001 + idx,
                    "ticker": sym,
                    "score": float(idx - 2.5),
                }
            )
    base_df = pl.DataFrame(base_rows)

    # NLP signal partially correlated with base + independent alpha
    nlp_df = pl.DataFrame(
        {
            "date": [d1, d1, d1, d1, d2, d2],
            "ticker": ["AAPL", "MSFT", "NVDA", "EZA", "AAPL", "MSFT"],
            "score": [-1.0, 0.8, 1.5, -0.5, 1.2, -0.9],
        }
    )
    # Geo signal covers Track B ETFs only
    geo_df = pl.DataFrame(
        {
            "date": [d1, d1, d1, d2, d2, d2],
            "ticker": ["EZA", "DBA", "GLD", "EZA", "DBA", "GLD"],
            "score": [-1.4, 1.6, 0.7, -0.8, 1.1, 0.5],
        }
    )
    throttle_df = pl.DataFrame(
        {
            "date": [d1, d2],
            "exposure_throttle": [1.0, 0.50],
        }
    )

    blended = blend_orthogonal_signals(
        base_df,
        nlp_scores=nlp_df,
        geo_scores=geo_df,
        vol_throttle=throttle_df,
        weights=(0.65, 0.15, 0.20),
    )
    assert blended.height == base_df.height
    assert "blended_score" in blended.columns
    assert "nlp_score_orth" in blended.columns
    assert "geo_score_orth" in blended.columns

    # On d1 (4 overlapping NLP tickers), nlp_score_orth must be orthogonal to base_score_z
    d1_nlp = blended.filter((pl.col("date") == d1) & pl.col("nlp_score_orth").is_not_null())
    corr = float(
        np.corrcoef(
            d1_nlp["base_score_z"].to_numpy(),
            d1_nlp["nlp_score_orth"].to_numpy(),
        )[0, 1]
    )
    assert abs(corr) < 1e-6

    # NVDA on d2 has neither NLP nor geo. Throttle is recorded for exposure,
    # and is not multiplied into rank.
    nvda_d2 = blended.filter((pl.col("date") == d2) & (pl.col("ticker") == "NVDA")).row(
        0, named=True
    )
    assert nvda_d2["exposure_throttle"] == pytest.approx(0.50)
    assert nvda_d2["blended_score"] == pytest.approx(nvda_d2["base_score_z"])

    # Scalar throttle must not rescale ranks.
    half = blend_orthogonal_signals(base_df, vol_throttle=0.5)
    full = blend_orthogonal_signals(base_df, vol_throttle=1.0)
    assert np.allclose(half["blended_score"].to_numpy(), full["blended_score"].to_numpy())
    assert (half["exposure_throttle"] == 0.5).all()


def test_hard_gate_3_pass_fail_boundaries() -> None:
    """Hard Gate 3 passes iff Sharpe lift >= +0.15 OR MaxDD reduction >= 15%."""
    rng = np.random.default_rng(123)
    n = 504
    noise = rng.normal(0.0, 0.01, size=n)
    noise = noise - np.mean(noise)  # exact zero-mean noise
    base_std = float(np.std(noise, ddof=1))

    # Base series with Sharpe ~ 0.60 and an embedded drawdown shock
    base = 0.00038 + noise.copy()
    base[100:120] -= 0.008  # creates a clear ~16%+ drawdown episode

    # Case 1: Fail when enhanced is nearly identical (+0.05 Sharpe lift, ~2% DD reduction)
    tiny_lift = base + (0.05 * base_std / np.sqrt(252.0))
    res_fail = evaluate_hard_gate_3(base, tiny_lift)
    assert res_fail.gate_name == "hard_gate_3"
    assert res_fail.passed is False
    assert res_fail.metrics["sharpe_lift"] < 0.15
    assert res_fail.metrics["maxdd_reduction_pct"] < 0.15

    # Case 2: Pass via Sharpe lift >= +0.15 alone (without cutting the drawdown by 15%)
    sharpe_boost = base.copy()
    extra_mean = 0.22 * float(np.std(base, ddof=1)) / np.sqrt(252.0)
    # Apply lift outside the drawdown window so MaxDD stays essentially unchanged
    mask = np.ones(n, dtype=bool)
    mask[100:120] = False
    sharpe_boost[mask] += extra_mean * (n / mask.sum())
    res_sharpe = evaluate_hard_gate_3(base, sharpe_boost)
    assert res_sharpe.passed is True
    assert res_sharpe.metrics["sharpe_lift"] >= 0.15

    # Case 3: Pass via MaxDD reduction >= 15% alone (vol-throttled returns: ~0 Sharpe lift,
    # ~30% drawdown reduction)
    dd_reduced = base * 0.70
    res_dd = evaluate_hard_gate_3(base, dd_reduced)
    assert res_dd.passed is True
    assert res_dd.metrics["maxdd_reduction_pct"] >= 0.15
    assert res_dd.metrics["sharpe_lift"] < 0.15

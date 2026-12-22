"""Hard Gate 0 Automated CI Suite: Bitemporal PIT & Anti-Leakage Invariants."""

from __future__ import annotations

import io
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cupel.config import CupelSettings
from cupel.data import (
    MARKET_TZ,
    AlfredIngestor,
    PITStore,
    SharadarIngestor,
    decision_timestamp_utc,
    generate_synthetic_pit_lake,
    next_trading_day_open_utc,
    run_pit_qa,
)
from cupel.schemas import (
    DEFAULT_MACRO_SERIES,
    HEDGE_TICKER,
    TABLE_ACTIONS,
    TABLE_FUNDAMENTALS,
    TABLE_MACRO,
    TABLE_PRICES,
    TABLE_SP500,
    TABLE_TICKERS,
    TRACK_B_ETFS,
    AlphaPrediction,
    FillRecord,
    GateCheckResult,
    OrderIntent,
    PortfolioWeight,
    RiskCheckResult,
    ValidationSummary,
)


@pytest.fixture(scope="module")
def synthetic_lake_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    lake_dir = tmp_path_factory.mktemp("pit_lake")
    generate_synthetic_pit_lake(lake_dir, seed=42, n_equities=60, start_year=2013, end_year=2025)
    return lake_dir


def _copy_store(src_dir: Path, dst_dir: Path) -> PITStore:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            (dst_dir / item.name).write_bytes(item.read_bytes())
    return PITStore(dst_dir)


def _ipc_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_ipc(buf)
    return buf.getvalue()


def test_future_perturbation_bit_identical(synthetic_lake_dir: Path, tmp_path: Path) -> None:
    """Corrupting rows with date > t or available_time > t must leave panel(<=t) bit-identical."""
    store = _copy_store(synthetic_lake_dir, tmp_path / "perturb")
    cutoff = date(2020, 6, 30)
    cutoff_ts = decision_timestamp_utc(cutoff)

    panel_before = store.build_pit_panel(date(2014, 1, 2), cutoff, as_of_date=cutoff)
    assert panel_before.height > 10_000
    assert panel_before["date"].max() <= cutoff

    rng = np.random.default_rng(999)

    # 1. Corrupt future prices (date > t or available_time > t)
    prices = store.read_raw_table(TABLE_PRICES)
    fut_price_mask = (pl.col("date") > cutoff) | (pl.col("available_time") > cutoff_ts)
    rand_px = pl.Series("r", rng.uniform(1.0, 9999.0, size=prices.height))
    prices_corrupt = prices.with_columns(
        [
            pl.when(fut_price_mask).then(rand_px).otherwise(pl.col("close")).alias("close"),
            pl.when(fut_price_mask).then(rand_px).otherwise(pl.col("closeadj")).alias("closeadj"),
            pl.when(fut_price_mask)
            .then(rand_px * 100.0)
            .otherwise(pl.col("volume"))
            .alias("volume"),
        ]
    )
    store.write_table(TABLE_PRICES, prices_corrupt)

    # 2. Corrupt future fundamentals (available_time > t or datekey >= t)
    funds = store.read_raw_table(TABLE_FUNDAMENTALS)
    fut_fund_mask = (pl.col("available_time") > cutoff_ts) | (pl.col("datekey") >= cutoff)
    rand_rev = pl.Series("rr", rng.uniform(-1e12, 1e12, size=funds.height))
    funds_corrupt = funds.with_columns(
        [
            pl.when(fut_fund_mask).then(rand_rev).otherwise(pl.col("revenue")).alias("revenue"),
            pl.when(fut_fund_mask).then(rand_rev).otherwise(pl.col("netinc")).alias("netinc"),
            pl.when(fut_fund_mask).then(rand_rev).otherwise(pl.col("ebitda")).alias("ebitda"),
        ]
    )
    store.write_table(TABLE_FUNDAMENTALS, funds_corrupt)

    # 3. Corrupt future SP500 constituents (date > t or available_time > t)
    sp500 = store.read_raw_table(TABLE_SP500)
    fut_sp_mask = (pl.col("date") > cutoff) | (pl.col("available_time") > cutoff_ts)
    sp500_corrupt = sp500.with_columns(
        pl.when(fut_sp_mask)
        .then(
            pl.when(pl.col("action") == "added").then(pl.lit("removed")).otherwise(pl.lit("added"))
        )
        .otherwise(pl.col("action"))
        .alias("action")
    )
    store.write_table(TABLE_SP500, sp500_corrupt)

    # 4. Corrupt future macro vintages (date > t or available_time > t)
    macro = store.read_raw_table(TABLE_MACRO)
    fut_macro_mask = (pl.col("date") > cutoff) | (pl.col("available_time") > cutoff_ts)
    rand_m = pl.Series("rm", rng.uniform(-5000.0, 5000.0, size=macro.height))
    macro_corrupt = macro.with_columns(
        pl.when(fut_macro_mask).then(rand_m).otherwise(pl.col("value")).alias("value")
    )
    store.write_table(TABLE_MACRO, macro_corrupt)

    # 5. Corrupt future ticker classifications and delist flags
    tickers = store.read_raw_table(TABLE_TICKERS)
    fut_ticker_mask = pl.col("available_time") > cutoff_ts
    tickers_corrupt = tickers.with_columns(
        [
            pl.when(fut_ticker_mask)
            .then(pl.lit("CORRUPTED_SECTOR"))
            .otherwise(pl.col("sector"))
            .alias("sector"),
            pl.when(fut_ticker_mask)
            .then(pl.lit(True))
            .otherwise(pl.col("isdelisted"))
            .alias("isdelisted"),
        ]
    )
    store.write_table(TABLE_TICKERS, tickers_corrupt)

    # 6. Corrupt future corporate actions
    actions = store.read_raw_table(TABLE_ACTIONS)
    fut_action_mask = (pl.col("date") > cutoff) | (pl.col("available_time") > cutoff_ts)
    actions_corrupt = actions.with_columns(
        pl.when(fut_action_mask).then(pl.lit(9999.0)).otherwise(pl.col("value")).alias("value")
    )
    store.write_table(TABLE_ACTIONS, actions_corrupt)

    panel_after = store.build_pit_panel(date(2014, 1, 2), cutoff, as_of_date=cutoff)

    assert panel_before.shape == panel_after.shape
    assert panel_before.columns == panel_after.columns
    assert panel_before.equals(panel_after)
    assert _ipc_bytes(panel_before) == _ipc_bytes(panel_after)


def test_survivorship_delisted_tickers_included(synthetic_lake_dir: Path) -> None:
    """Delisted tickers must exist before delisting and drop out cleanly afterwards."""
    store = PITStore(synthetic_lake_dir)
    tickers = store.read_raw_table(TABLE_TICKERS)
    delisted = tickers.filter(pl.col("isdelisted"))
    assert delisted.height == 10

    actions = store.read_raw_table(TABLE_ACTIONS).filter(pl.col("action") == "delisted")
    assert actions.height == 10

    for row in delisted.iter_rows(named=True):
        perm = int(row["permaticker"])
        delist_date: date = row["lastpricedate"]
        before_date = delist_date - timedelta(days=30)
        after_date = delist_date + timedelta(days=10)

        uni_before = store.get_universe(before_date, sp500_only=True)
        uni_after = store.get_universe(after_date, sp500_only=True)
        assert perm in uni_before["permaticker"].to_list()
        assert perm not in uni_after["permaticker"].to_list()

        # Verify panel contains pre-delist bars and zero post-delist bars
        sub_panel = store.build_pit_panel(
            before_date,
            after_date,
            as_of_date=after_date,
            sp500_only=True,
        ).filter(pl.col("permaticker") == perm)
        assert sub_panel.height > 0
        assert sub_panel["date"].max() <= delist_date


def test_restatement_pit_visibility(synthetic_lake_dir: Path) -> None:
    """Restated fundamental must be invisible before its available_time and visible on/after it."""
    store = PITStore(synthetic_lake_dir)
    funds = store.read_raw_table(TABLE_FUNDAMENTALS)

    # Locate a (permaticker, event_time) pair with an original filing and a subsequent restatement
    dupes = (
        funds.group_by(["permaticker", "event_time"])
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= 2)
        .sort(["permaticker", "event_time"])
    )
    assert dupes.height > 0

    first_pair = dupes.row(0, named=True)
    perm = int(first_pair["permaticker"])
    ev_time = first_pair["event_time"]

    versions = (
        funds.filter((pl.col("permaticker") == perm) & (pl.col("event_time") == ev_time))
        .sort("available_time")
        .to_dicts()
    )
    orig, restated = versions[0], versions[1]
    assert orig["revenue"] != restated["revenue"]

    # Query strictly before restatement datekey (after original is visible)
    orig_visible_day = orig["available_time"].date() + timedelta(days=2)
    restate_before_day = restated["datekey"]  # strict T+1 -> invisible on datekey itself
    restate_after_day = restated["available_time"].date() + timedelta(days=2)

    assert orig_visible_day <= restate_before_day < restate_after_day

    pit_orig = store.get_fundamentals_pit(orig_visible_day).filter(
        (pl.col("permaticker") == perm) & (pl.col("event_time") == ev_time)
    )
    assert pit_orig.height == 1
    assert pit_orig["revenue"].item() == pytest.approx(orig["revenue"])

    pit_before_restate = store.get_fundamentals_pit(restate_before_day).filter(
        (pl.col("permaticker") == perm) & (pl.col("event_time") == ev_time)
    )
    assert pit_before_restate.height == 1
    assert pit_before_restate["revenue"].item() == pytest.approx(orig["revenue"])

    pit_after_restate = store.get_fundamentals_pit(restate_after_day).filter(
        (pl.col("permaticker") == perm) & (pl.col("event_time") == ev_time)
    )
    assert pit_after_restate.height == 1
    assert pit_after_restate["revenue"].item() == pytest.approx(restated["revenue"])


def test_after_hours_filing_t_plus_1_rule(synthetic_lake_dir: Path, tmp_path: Path) -> None:
    """After-hours filing (>16:00 ET on date t) must be invisible on t and visible on t+1."""
    store = _copy_store(synthetic_lake_dir, tmp_path / "t_plus_1")

    # Pick an active non-delisted SP500 equity and two consecutive trading days (t, t+1)
    perm = 100015
    prices = store.get_prices(date(2021, 5, 10), start_date=date(2021, 5, 1), permatickers=[perm])
    trading_days = prices["date"].unique().sort().to_list()
    t_day = trading_days[2]  # e.g. Wednesday
    t_plus_1 = trading_days[3]  # next trading day (Thursday)

    # Case A: Filing arrives at 16:30 ET on date t (after 16:00 ET close), even with datekey=t-1
    after_hours_ts = datetime(
        t_day.year, t_day.month, t_day.day, 16, 30, tzinfo=MARKET_TZ
    ).astimezone(UTC)
    marker_revenue = 9_999_888_777.0
    q_end = date(2021, 4, 30)

    existing_funds = store.read_raw_table(TABLE_FUNDAMENTALS)
    ticker_sym = existing_funds.filter(pl.col("permaticker") == perm)["ticker"].item(0)
    injected = pl.DataFrame(
        {
            "permaticker": [perm],
            "ticker": [ticker_sym],
            "dimension": ["ARQ"],
            "calendardate": [q_end],
            "reportperiod": [q_end],
            "datekey": [t_day - timedelta(days=1)],
            "revenue": [marker_revenue],
            "netinc": [1_111_222_333.0],
            "ebitda": [2_222_333_444.0],
            "equity": [5_000_000_000.0],
            "debt": [1_000_000_000.0],
            "fcf": [900_000_000.0],
            "shareswa": [100_000_000.0],
            "event_time": [decision_timestamp_utc(q_end)],
            "available_time": [after_hours_ts],
        }
    ).with_columns(
        [
            pl.col("permaticker").cast(pl.Int64),
            pl.col("calendardate").cast(pl.Date),
            pl.col("reportperiod").cast(pl.Date),
            pl.col("datekey").cast(pl.Date),
            pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
        ]
    )
    store.write_table(TABLE_FUNDAMENTALS, pl.concat([existing_funds, injected], how="vertical"))

    # Not visible on t_day via get_fundamentals_pit
    pit_t = store.get_fundamentals_pit(t_day, latest_only=True).filter(
        pl.col("permaticker") == perm
    )
    assert pit_t["revenue"].item() != pytest.approx(marker_revenue)

    # Visible on t_plus_1 via get_fundamentals_pit
    pit_t1 = store.get_fundamentals_pit(t_plus_1, latest_only=True).filter(
        pl.col("permaticker") == perm
    )
    assert pit_t1["revenue"].item() == pytest.approx(marker_revenue)

    # Same invariant must hold inside build_pit_panel
    panel = store.build_pit_panel(t_day, t_plus_1, as_of_date=t_plus_1).filter(
        pl.col("permaticker") == perm
    )
    rev_on_t = panel.filter(pl.col("date") == t_day)["revenue"].item()
    rev_on_t1 = panel.filter(pl.col("date") == t_plus_1)["revenue"].item()
    assert rev_on_t != pytest.approx(marker_revenue)
    assert rev_on_t1 == pytest.approx(marker_revenue)

    # Case B: Strict T+1 datekey rule — even if available_time is 10:00 ET on datekey == t_day
    morning_ts = datetime(t_day.year, t_day.month, t_day.day, 10, 0, tzinfo=MARKET_TZ).astimezone(
        UTC
    )
    marker_rev_b = 8_888_777_666.0
    injected_b = injected.with_columns(
        [
            pl.lit(t_day).cast(pl.Date).alias("datekey"),
            pl.lit(marker_rev_b).alias("revenue"),
            pl.lit(morning_ts).cast(pl.Datetime("us", "UTC")).alias("available_time"),
        ]
    )
    store.write_table(TABLE_FUNDAMENTALS, pl.concat([existing_funds, injected_b], how="vertical"))

    panel_b = store.build_pit_panel(t_day, t_plus_1, as_of_date=t_plus_1).filter(
        pl.col("permaticker") == perm
    )
    rev_b_t = panel_b.filter(pl.col("date") == t_day)["revenue"].item()
    rev_b_t1 = panel_b.filter(pl.col("date") == t_plus_1)["revenue"].item()
    assert rev_b_t != pytest.approx(marker_rev_b)
    assert rev_b_t1 == pytest.approx(marker_rev_b)


def test_pandera_qa_and_sha256_manifests(synthetic_lake_dir: Path, tmp_path: Path) -> None:
    """Pandera QA and SHA-256 manifest checks must pass cleanly and detect tampering/violations."""
    store = _copy_store(synthetic_lake_dir, tmp_path / "qa")

    manifest_res = store.verify_manifests()
    assert manifest_res.passed is True

    qa_res = run_pit_qa(store)
    assert qa_res.passed is True, qa_res.details

    # 1. Tamper with a Parquet file directly on disk without updating manifests.json
    prices_path = store.table_path(TABLE_PRICES)
    raw_df = pl.read_parquet(prices_path)
    tampered_df = raw_df.with_columns((pl.col("close") * 1.0001).alias("close"))
    tampered_df.write_parquet(prices_path, compression="zstd")

    tampered_manifest = store.verify_manifests()
    assert tampered_manifest.passed is False
    assert "SHA-256 mismatch" in tampered_manifest.details

    tampered_qa = run_pit_qa(store)
    assert tampered_qa.passed is False

    # 2. Write a bitemporal violation (available_time < event_time) cleanly through write_table
    #    so manifests pass, and verify Pandera QA catches the bitemporal violation
    store.write_table(TABLE_PRICES, raw_df)
    assert store.verify_manifests().passed is True

    bad_bitemporal = raw_df.with_columns(
        pl.when(pl.int_range(0, pl.len()) == 0)
        .then(pl.col("event_time") - pl.duration(days=5))
        .otherwise(pl.col("available_time"))
        .alias("available_time")
    )
    store.write_table(TABLE_PRICES, bad_bitemporal)
    bad_qa = run_pit_qa(store)
    assert bad_qa.passed is False
    assert "available_ge_event_time" in bad_qa.details


def test_synthetic_lake_speed_and_coverage(tmp_path: Path) -> None:
    """Synthetic 12-year PIT lake must build in <3s and include Track A + Track B + macro."""
    t0 = time.perf_counter()
    store = generate_synthetic_pit_lake(
        tmp_path / "speed", seed=7, n_equities=60, start_year=2013, end_year=2025
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"Synthetic lake took {elapsed:.2f}s (budget <3.0s)"

    tickers = store.read_raw_table(TABLE_TICKERS)
    symbols = set(tickers["ticker"].to_list())
    assert HEDGE_TICKER in symbols
    for etf in TRACK_B_ETFS:
        assert etf in symbols

    equities = tickers.filter(pl.col("category") == "Domestic Common Stock").unique(
        subset=["permaticker"]
    )
    assert equities.height == 60
    assert equities["sector"].n_unique() == 8

    macro = store.read_raw_table(TABLE_MACRO)
    assert set(DEFAULT_MACRO_SERIES).issubset(set(macro["series_id"].unique().to_list()))

    # Verify panel joins Track B ETFs when requested and macro columns are populated
    panel = store.build_pit_panel(
        date(2020, 1, 2),
        date(2020, 3, 31),
        as_of_date=date(2020, 3, 31),
        sp500_only=True,
        include_etfs=True,
    )
    panel_syms = set(panel["ticker"].unique().to_list())
    assert HEDGE_TICKER in panel_syms
    assert set(TRACK_B_ETFS).issubset(panel_syms)
    for sid in DEFAULT_MACRO_SERIES:
        col = f"macro_{sid.lower()}"
        assert col in panel.columns
        assert panel[col].null_count() == 0


def test_sharadar_alfred_ingestors_and_contracts(tmp_path: Path) -> None:
    """Verify Sharadar bulk ZIP ingestion, ALFRED normalization, and frozen Pydantic contracts."""
    ingestor = SharadarIngestor()
    tickers_raw = pl.DataFrame(
        {
            "permaticker": [1001],
            "ticker": ["AAPL"],
            "name": ["Apple Inc"],
            "sector": ["Technology"],
            "industry": ["Consumer Electronics"],
            "category": ["Domestic Common Stock"],
            "isdelisted": ["N"],
            "firstpricedate": ["2010-01-04"],
            "lastpricedate": ["2025-12-31"],
        }
    )
    t_norm = ingestor.normalize_tickers(tickers_raw)
    tmap = ingestor.build_tickers_map(t_norm)
    assert tmap == {"AAPL": 1001}

    reused = pl.DataFrame(
        {
            "permaticker": [1, 2],
            "ticker": ["FB", "FB"],
            "name": ["Old FB", "New FB"],
            "sector": ["Technology", "Technology"],
            "industry": ["Internet", "Internet"],
            "category": ["Domestic Common Stock", "Domestic Common Stock"],
            "isdelisted": [True, False],
            "firstpricedate": [date(2012, 5, 18), date(2022, 6, 9)],
            "lastpricedate": [date(2022, 6, 8), None],
            "event_time": [
                datetime(2012, 5, 18, tzinfo=UTC),
                datetime(2022, 6, 9, tzinfo=UTC),
            ],
            "available_time": [
                datetime(2012, 5, 18, tzinfo=UTC),
                datetime(2022, 6, 9, tzinfo=UTC),
            ],
        }
    ).with_columns(
        [
            pl.col("firstpricedate").cast(pl.Date),
            pl.col("lastpricedate").cast(pl.Date),
            pl.col("event_time").dt.cast_time_unit("us"),
            pl.col("available_time").dt.cast_time_unit("us"),
        ]
    )
    assert ingestor.build_tickers_map(reused, as_of=date(2020, 1, 2)) == {"FB": 1}
    assert ingestor.build_tickers_map(reused, as_of=date(2023, 1, 3)) == {"FB": 2}

    # Test ZIP ingestion for SF1 ARQ with strict T+1 UTC market-open rule
    sf1_csv = (
        "ticker,dimension,calendardate,reportperiod,datekey,revenue,netinc,ebitda,equity,debt,fcf,shareswa\n"
        "AAPL,ARQ,2024-03-31,2024-03-31,2024-05-03,90000,23000,30000,74000,104000,20000,15000\n"
        "AAPL,MRQ,2024-03-31,2024-03-31,2024-05-03,99999,23000,30000,74000,104000,20000,15000\n"
    )
    zip_path = tmp_path / "SF1.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("SF1.csv", sf1_csv)

    store = PITStore(tmp_path / "ingested")
    sf1_norm = ingestor.ingest_file("SF1", zip_path, tickers_map=tmap, store=store)
    assert sf1_norm.height == 1  # MRQ filtered out, only ARQ kept
    assert sf1_norm["available_time"].item() == next_trading_day_open_utc(date(2024, 5, 3))

    # Test ALFRED observation normalization (drops '.' missing entries, preserves vintages)
    alfred_df = AlfredIngestor.normalize_observations(
        "CPIAUCSL",
        [
            {"date": "2024-01-01", "realtime_start": "2024-02-13", "value": "308.417"},
            {"date": "2024-01-01", "realtime_start": "2024-04-10", "value": "308.500"},
            {"date": "2024-02-01", "realtime_start": "2024-03-12", "value": "."},
        ],
    )
    assert alfred_df.height == 2
    assert (alfred_df["available_time"] >= alfred_df["event_time"]).all()

    # Smoke-check frozen config & Pydantic contracts
    settings = CupelSettings()
    assert settings.capital_usd == 20_000.0
    assert settings.max_single_weight == 0.05
    assert settings.max_sector_weight == 0.20
    assert settings.max_gross_leverage == 1.5

    pred = AlphaPrediction(
        date=date(2025, 1, 2),
        permaticker=1001,
        ticker="AAPL",
        score=1.42,
        expected_return=0.018,
        vol_20d=0.22,
        sector="Technology",
        model_id="lgbm_v1",
    )
    weight = PortfolioWeight(
        date=pred.date,
        permaticker=pred.permaticker,
        ticker=pred.ticker,
        target_weight=0.045,
        side="long",
        is_hedge=False,
    )
    risk = RiskCheckResult(
        approved=True,
        kill_switch_level="none",
        gross_leverage=1.15,
        net_exposure=0.85,
        max_single_weight=0.045,
        max_sector_weight=0.18,
        violations=[],
    )
    intent = OrderIntent(
        order_id="ord-1",
        date=pred.date,
        permaticker=pred.permaticker,
        ticker=pred.ticker,
        side="buy",
        quantity=10.0,
        target_weight=weight.target_weight,
    )
    fill = FillRecord(
        fill_id="fill-1",
        order_id=intent.order_id,
        filled_at=datetime(2025, 1, 2, 15, 0, tzinfo=UTC),
        permaticker=intent.permaticker,
        ticker=intent.ticker,
        side=intent.side,
        quantity=10.0,
        fill_price=195.5,
        commission_usd=0.35,
    )
    gate = GateCheckResult(gate_name="gate_0", passed=True, metrics={"leakage": 0.0})
    summary = ValidationSummary(
        net_sharpe=1.05,
        cagr=0.14,
        max_drawdown=-0.09,
        dsr=0.97,
        pbo=0.08,
        n_eff_trials=12.5,
        ff5_alpha_tstat=2.45,
        annual_turnover=2.8,
        gate_passed=True,
    )
    assert risk.approved and fill.commission_usd == 0.35 and gate.passed and summary.gate_passed


def test_env_aliases_and_sep_sfp_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unprefixed credential aliases load, and SFP ingest must not wipe SEP prices."""
    monkeypatch.delenv("CUPEL_SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("CUPEL_FRED_API_KEY", raising=False)
    monkeypatch.setenv("SHARADAR_API_KEY", "sharadar-fixture")
    monkeypatch.setenv("FRED_API_KEY", "fred-fixture")
    settings = CupelSettings()
    assert settings.sharadar_api_key == "sharadar-fixture"
    assert settings.fred_api_key == "fred-fixture"

    store = PITStore(tmp_path / "merge")
    ingestor = SharadarIngestor()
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
        [
            pl.lit(200001).alias("permaticker"),
            pl.lit("SPY").alias("ticker"),
        ]
    )
    sep_path = tmp_path / "SEP.csv"
    sfp_path = tmp_path / "SFP.csv"
    sep.write_csv(sep_path)
    sfp.write_csv(sfp_path)
    ingestor.ingest_file("SEP", sep_path, store=store)
    ingestor.ingest_file("SFP", sfp_path, store=store)
    prices = store.read_raw_table(TABLE_PRICES)
    assert set(prices["ticker"].to_list()) == {"AAPL", "SPY"}

    # API write path uses the same merge helper
    ingestor._write_normalized(store, "SFP", ingestor.normalize_prices(sfp))
    prices_again = store.read_raw_table(TABLE_PRICES)
    assert set(prices_again["ticker"].to_list()) == {"AAPL", "SPY"}

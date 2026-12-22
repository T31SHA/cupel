"""Pandera-backed Point-in-Time data quality assurance suite."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from cupel.data.pit_store import PITStore
from cupel.schemas import (
    TABLE_ACTIONS,
    TABLE_EVENTS,
    TABLE_FUNDAMENTALS,
    TABLE_MACRO,
    TABLE_PRICES,
    TABLE_SP500,
    TABLE_TICKERS,
    GateCheckResult,
)

UTC_DT = pl.Datetime("us", "UTC")


def _bitemporal_check(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col("available_time") >= pl.col("event_time"))


def _high_ge_low_check(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col("high") >= pl.col("low"))


def _unique_permaticker_date_check(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.struct(["permaticker", "date"]).is_duplicated().not_())


def _valid_action_value_check(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(
        pl.when(pl.col("action") == "split")
        .then(pl.col("value") > 0.0)
        .when(pl.col("action") == "dividend")
        .then(pl.col("value") >= 0.0)
        .otherwise(pl.col("value").is_not_null())
    )


PRICES_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "date": pa.Column(pl.Date, nullable=False),
        "open": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "high": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "low": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "close": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "volume": pa.Column(pl.Float64, nullable=False, checks=pa.Check.ge(0.0)),
        "closeadj": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "closeunadj": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "adj_factor": pa.Column(pl.Float64, nullable=False, checks=pa.Check.gt(0.0)),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[
        pa.Check(_bitemporal_check, name="available_ge_event_time"),
        pa.Check(_high_ge_low_check, name="high_ge_low"),
        pa.Check(_unique_permaticker_date_check, name="unique_permaticker_date"),
    ],
    strict=False,
)

FUNDAMENTALS_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "dimension": pa.Column(
            pl.String, nullable=False, checks=pa.Check.isin(["ARQ", "ART", "ARY"])
        ),
        "calendardate": pa.Column(pl.Date, nullable=False),
        "reportperiod": pa.Column(pl.Date, nullable=False),
        "datekey": pa.Column(pl.Date, nullable=False),
        "revenue": pa.Column(pl.Float64, nullable=True),
        "netinc": pa.Column(pl.Float64, nullable=True),
        "ebitda": pa.Column(pl.Float64, nullable=True),
        "equity": pa.Column(pl.Float64, nullable=True),
        "debt": pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(0.0)),
        "fcf": pa.Column(pl.Float64, nullable=True),
        "shareswa": pa.Column(pl.Float64, nullable=True, checks=pa.Check.gt(0.0)),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[pa.Check(_bitemporal_check, name="available_ge_event_time")],
    strict=False,
)

SP500_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "date": pa.Column(pl.Date, nullable=False),
        "action": pa.Column(
            pl.String,
            nullable=False,
            checks=pa.Check.isin(["added", "removed", "current", "historical"]),
        ),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[pa.Check(_bitemporal_check, name="available_ge_event_time")],
    strict=False,
)

ACTIONS_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "date": pa.Column(pl.Date, nullable=False),
        "action": pa.Column(pl.String, nullable=False),
        "value": pa.Column(pl.Float64, nullable=False),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[
        pa.Check(_bitemporal_check, name="available_ge_event_time"),
        pa.Check(_valid_action_value_check, name="valid_action_value"),
    ],
    strict=False,
)

def _unique_permaticker_available_check(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(
        pl.struct(["permaticker", "available_time"]).is_duplicated().not_()
    )


TICKERS_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "name": pa.Column(pl.String, nullable=False),
        "sector": pa.Column(pl.String, nullable=False),
        "industry": pa.Column(pl.String, nullable=False),
        "category": pa.Column(pl.String, nullable=False),
        "isdelisted": pa.Column(pl.Boolean, nullable=False),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[
        pa.Check(_bitemporal_check, name="available_ge_event_time"),
        pa.Check(_unique_permaticker_available_check, name="unique_permaticker_available_time"),
    ],
    strict=False,
)

EVENTS_SCHEMA = pa.DataFrameSchema(
    columns={
        "permaticker": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "ticker": pa.Column(pl.String, nullable=False),
        "date": pa.Column(pl.Date, nullable=False),
        "eventcodes": pa.Column(pl.String, nullable=False),
        "event_text": pa.Column(pl.String, nullable=False),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[pa.Check(_bitemporal_check, name="available_ge_event_time")],
    strict=False,
)

MACRO_SCHEMA = pa.DataFrameSchema(
    columns={
        "series_id": pa.Column(pl.String, nullable=False),
        "date": pa.Column(pl.Date, nullable=False),
        "value": pa.Column(pl.Float64, nullable=False),
        "realtime_start": pa.Column(pl.Date, nullable=False),
        "event_time": pa.Column(UTC_DT, nullable=False),
        "available_time": pa.Column(UTC_DT, nullable=False),
    },
    checks=[pa.Check(_bitemporal_check, name="available_ge_event_time")],
    strict=False,
)

TABLE_SCHEMAS: dict[str, pa.DataFrameSchema] = {
    TABLE_PRICES: PRICES_SCHEMA,
    TABLE_FUNDAMENTALS: FUNDAMENTALS_SCHEMA,
    TABLE_SP500: SP500_SCHEMA,
    TABLE_ACTIONS: ACTIONS_SCHEMA,
    TABLE_TICKERS: TICKERS_SCHEMA,
    TABLE_EVENTS: EVENTS_SCHEMA,
    TABLE_MACRO: MACRO_SCHEMA,
}


def run_pit_qa(store: PITStore) -> GateCheckResult:
    """Validate SHA-256 manifests and Pandera bitemporal/integrity schemas across all PIT tables."""
    errors: list[str] = []
    metrics: dict[str, float] = {}

    manifest_check = store.verify_manifests()
    metrics["manifest_valid"] = 1.0 if manifest_check.passed else 0.0
    if not manifest_check.passed:
        errors.append(f"manifests: {manifest_check.details}")

    tables_validated = 0
    for table_name, schema in TABLE_SCHEMAS.items():
        if not store.has_table(table_name):
            errors.append(f"missing required table '{table_name}'")
            continue
        df = store.read_raw_table(table_name)
        metrics[f"{table_name}_rows"] = float(df.height)
        try:
            schema.validate(df, lazy=True)
            tables_validated += 1
        except pa.errors.SchemaErrors as exc:
            errors.append(f"{table_name}: {exc}")
        except pa.errors.SchemaError as exc:
            errors.append(f"{table_name}: {exc}")

    metrics["tables_validated"] = float(tables_validated)
    metrics["error_count"] = float(len(errors))
    passed = len(errors) == 0
    return GateCheckResult(
        gate_name="pit_qa",
        passed=passed,
        metrics=metrics,
        thresholds={"error_count": 0.0, "manifest_valid": 1.0},
        details="All PIT Pandera & manifest QA checks passed." if passed else " | ".join(errors),
    )

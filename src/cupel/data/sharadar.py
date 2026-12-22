"""Sharadar Direct ingestion (bulk CSV/Parquet ZIP & Nasdaq Data Link API)."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from cupel.data.pit_store import (
    PITStore,
    decision_timestamp_utc,
    next_trading_day_open_utc,
)
from cupel.schemas import (
    ACTION_COLUMNS,
    EVENT_COLUMNS,
    FUNDAMENTAL_COLUMNS,
    PRICE_COLUMNS,
    SP500_COLUMNS,
    TABLE_ACTIONS,
    TABLE_EVENTS,
    TABLE_FUNDAMENTALS,
    TABLE_PRICES,
    TABLE_SP500,
    TABLE_TICKERS,
    TICKER_COLUMNS,
)

SHARADAR_API_BASE = "https://data.nasdaq.com/api/v3/datatables/SHARADAR"

TABLE_ROUTING: dict[str, str] = {
    "SEP": TABLE_PRICES,
    "SFP": TABLE_PRICES,
    "SF1": TABLE_FUNDAMENTALS,
    "SP500": TABLE_SP500,
    "ACTIONS": TABLE_ACTIONS,
    "TICKERS": TABLE_TICKERS,
    "EVENTS": TABLE_EVENTS,
}


def _parse_date_col(col_name: str) -> pl.Expr:
    return pl.col(col_name).cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)


def _date_to_decision_ts_series(dates: pl.Series) -> pl.Series:
    return pl.Series(
        [decision_timestamp_utc(d) if d is not None else None for d in dates.to_list()],
        dtype=pl.Datetime("us", "UTC"),
    )


def _date_to_t_plus_1_open_series(dates: pl.Series) -> pl.Series:
    return pl.Series(
        [next_trading_day_open_utc(d) if d is not None else None for d in dates.to_list()],
        dtype=pl.Datetime("us", "UTC"),
    )


def _ensure_permaticker(
    df: pl.DataFrame,
    tickers_map: dict[str, int] | None = None,
    *,
    tickers_history: pl.DataFrame | None = None,
    date_col: str | None = None,
) -> pl.DataFrame:
    if "permaticker" in df.columns:
        return df.with_columns(pl.col("permaticker").cast(pl.Int64))
    if tickers_history is not None and date_col is not None and date_col in df.columns:
        return SharadarIngestor.resolve_permatickers(df, tickers_history, date_col=date_col)
    if tickers_map is None:
        raise ValueError(
            "Input Sharadar DataFrame lacks 'permaticker'; pass `tickers_map` built from TICKERS."
        )
    mapping_df = pl.DataFrame(
        {
            "ticker": list(tickers_map.keys()),
            "permaticker": [int(v) for v in tickers_map.values()],
        }
    )
    return df.join(mapping_df, on="ticker", how="inner")


class SharadarIngestor:
    """Ingests Sharadar Direct tables (`SEP`, `SFP`, `SF1`, `SP500`, `ACTIONS`, `TICKERS`).

    Normalizes permanent security keys (`permaticker`), `event_time`, and `available_time`
    using strict T+1 UTC market-open visibility for fundamentals (`datekey`).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = SHARADAR_API_BASE,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def build_tickers_map(
        tickers_df: pl.DataFrame,
        *,
        as_of: date | datetime | None = None,
    ) -> dict[str, int]:
        """Build a reuse-safe `ticker -> permaticker` lookup as of a decision date.

        When a symbol is reused by a later `permaticker`, the mapping keeps the security
        whose listing window covers `as_of`. Rows that are not yet available are ignored.
        """
        if tickers_df.is_empty():
            return {}
        hist = tickers_df
        if as_of is not None:
            cutoff_ts = (
                as_of
                if isinstance(as_of, datetime)
                else decision_timestamp_utc(as_of)
            )
            if "available_time" in hist.columns:
                hist = hist.filter(pl.col("available_time") <= cutoff_ts)
            as_of_date = as_of.date() if isinstance(as_of, datetime) else as_of
            if "firstpricedate" in hist.columns:
                hist = hist.filter(
                    pl.col("firstpricedate").is_null() | (pl.col("firstpricedate") <= as_of_date)
                )
            if "lastpricedate" in hist.columns:
                hist = hist.filter(
                    pl.col("lastpricedate").is_null() | (pl.col("lastpricedate") >= as_of_date)
                )
        if hist.is_empty():
            return {}
        sort_cols = ["ticker"]
        if "available_time" in hist.columns:
            sort_cols.append("available_time")
        if "firstpricedate" in hist.columns:
            sort_cols.append("firstpricedate")
        latest = hist.sort(sort_cols).unique(subset=["ticker"], keep="last")
        return dict(
            zip(
                latest["ticker"].to_list(),
                latest["permaticker"].cast(pl.Int64).to_list(),
                strict=True,
            )
        )

    @staticmethod
    def resolve_permatickers(
        df: pl.DataFrame,
        tickers_history: pl.DataFrame,
        *,
        date_col: str = "date",
    ) -> pl.DataFrame:
        """Attach `permaticker` using the ticker identity active on each row date."""
        if tickers_history.is_empty():
            raise ValueError("tickers_history is empty; cannot resolve reused tickers.")
        dates = df.select(pl.col(date_col).alias("_asof")).unique().to_series().to_list()
        frames: list[pl.DataFrame] = []
        for raw_d in dates:
            if raw_d is None:
                continue
            as_of = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
            mapping = SharadarIngestor.build_tickers_map(tickers_history, as_of=as_of)
            if not mapping:
                continue
            map_df = pl.DataFrame(
                {"ticker": list(mapping.keys()), "permaticker": list(mapping.values())}
            ).with_columns(pl.col("permaticker").cast(pl.Int64))
            part = df.filter(pl.col(date_col) == as_of).join(map_df, on="ticker", how="inner")
            frames.append(part)
        if not frames:
            return df.head(0).with_columns(pl.lit(None, dtype=pl.Int64).alias("permaticker"))
        return pl.concat(frames, how="vertical")

    @staticmethod
    def normalize_tickers(df: pl.DataFrame) -> pl.DataFrame:
        cols = {c.lower(): c for c in df.columns}
        renamed = df.rename({v: k for k, v in cols.items()})
        now_utc = datetime.now(UTC)
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                pl.col("name").cast(pl.String)
                if "name" in renamed.columns
                else pl.col("ticker").alias("name"),
                pl.col("sector").cast(pl.String).fill_null("Unknown")
                if "sector" in renamed.columns
                else pl.lit("Unknown").alias("sector"),
                pl.col("industry").cast(pl.String).fill_null("Unknown")
                if "industry" in renamed.columns
                else pl.lit("Unknown").alias("industry"),
                pl.col("category").cast(pl.String).fill_null("Domestic Common Stock")
                if "category" in renamed.columns
                else pl.lit("Domestic Common Stock").alias("category"),
                (
                    pl.col("isdelisted")
                    .cast(pl.String)
                    .str.to_uppercase()
                    .is_in(["Y", "TRUE", "1"])
                    if "isdelisted" in renamed.columns
                    else pl.lit(False)
                ).alias("isdelisted"),
                _parse_date_col("firstpricedate").alias("firstpricedate")
                if "firstpricedate" in renamed.columns
                else pl.lit(None, dtype=pl.Date).alias("firstpricedate"),
                _parse_date_col("lastpricedate").alias("lastpricedate")
                if "lastpricedate" in renamed.columns
                else pl.lit(None, dtype=pl.Date).alias("lastpricedate"),
            ]
        )
        # Anchor static ticker metadata at firstpricedate so PIT joins never leak future fields
        first_ts = out["firstpricedate"].map_elements(
            lambda d: (
                datetime(d.year, d.month, d.day, tzinfo=UTC)
                if isinstance(d, date)
                else datetime(1990, 1, 1, tzinfo=UTC)
            ),
            return_dtype=pl.Datetime("us", "UTC"),
        )
        if "lastupdated" in renamed.columns:
            lu_series = renamed.select(_parse_date_col("lastupdated")).to_series()
            avail_ts = _date_to_t_plus_1_open_series(lu_series)
        else:
            avail_ts = first_ts
        out = out.with_columns(
            [
                first_ts.alias("event_time"),
                pl.max_horizontal(avail_ts, first_ts).fill_null(now_utc).alias("available_time"),
            ]
        )
        # Keep bitemporal history. A reused ticker is a different permaticker; a later
        # snapshot of the same permaticker is a new available_time row.
        return (
            out.select(list(TICKER_COLUMNS))
            .unique(subset=["permaticker", "available_time"], keep="last")
            .sort(["permaticker", "available_time"])
        )

    @staticmethod
    def normalize_prices(
        df: pl.DataFrame,
        tickers_map: dict[str, int] | None = None,
        *,
        tickers_history: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        renamed = df.rename({c: c.lower() for c in df.columns})
        if "date" in renamed.columns:
            renamed = renamed.with_columns(_parse_date_col("date").alias("date"))
        renamed = _ensure_permaticker(
            renamed,
            tickers_map,
            tickers_history=tickers_history,
            date_col="date",
        )
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                _parse_date_col("date").alias("date"),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Float64).fill_null(0.0),
                (
                    pl.col("closeadj").cast(pl.Float64)
                    if "closeadj" in renamed.columns
                    else pl.col("close").cast(pl.Float64)
                ).alias("closeadj"),
                (
                    pl.col("closeunadj").cast(pl.Float64)
                    if "closeunadj" in renamed.columns
                    else pl.col("close").cast(pl.Float64)
                ).alias("closeunadj"),
            ]
        )
        out = out.with_columns(
            pl.when(pl.col("closeunadj") > 0)
            .then(pl.col("closeadj") / pl.col("closeunadj"))
            .otherwise(1.0)
            .alias("adj_factor")
        )
        close_ts = _date_to_decision_ts_series(out["date"])
        out = out.with_columns(
            [
                close_ts.alias("event_time"),
                close_ts.alias("available_time"),
            ]
        )
        return (
            out.select(list(PRICE_COLUMNS))
            .unique(subset=["permaticker", "date"], keep="last")
            .sort(["date", "permaticker"])
        )

    @staticmethod
    def normalize_fundamentals(
        df: pl.DataFrame,
        tickers_map: dict[str, int] | None = None,
        *,
        dimensions: tuple[str, ...] = ("ARQ", "ART"),
        tickers_history: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        renamed = df.rename({c: c.lower() for c in df.columns})
        if "datekey" in renamed.columns:
            renamed = renamed.with_columns(_parse_date_col("datekey").alias("datekey"))
        renamed = _ensure_permaticker(
            renamed,
            tickers_map,
            tickers_history=tickers_history,
            date_col="datekey",
        )
        if "dimension" in renamed.columns:
            renamed = renamed.filter(pl.col("dimension").is_in(list(dimensions)))
        else:
            renamed = renamed.with_columns(pl.lit("ARQ").alias("dimension"))

        metric_exprs = [
            (
                pl.col(col).cast(pl.Float64)
                if col in renamed.columns
                else pl.lit(None, dtype=pl.Float64).alias(col)
            )
            for col in ("revenue", "netinc", "ebitda", "equity", "debt", "fcf", "shareswa")
        ]
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                pl.col("dimension").cast(pl.String),
                _parse_date_col("calendardate").alias("calendardate"),
                _parse_date_col("reportperiod").alias("reportperiod"),
                _parse_date_col("datekey").alias("datekey"),
                *metric_exprs,
            ]
        )
        event_ts = _date_to_decision_ts_series(out["reportperiod"])
        # Strict T+1 UTC market-open rule from filing date (`datekey`)
        avail_ts = _date_to_t_plus_1_open_series(out["datekey"])
        out = out.with_columns(
            [
                event_ts.alias("event_time"),
                pl.max_horizontal(avail_ts, event_ts).alias("available_time"),
            ]
        )
        return out.select(list(FUNDAMENTAL_COLUMNS)).sort(
            ["permaticker", "available_time", "event_time"]
        )

    @staticmethod
    def normalize_sp500(
        df: pl.DataFrame,
        tickers_map: dict[str, int] | None = None,
    ) -> pl.DataFrame:
        renamed = df.rename({c: c.lower() for c in df.columns})
        renamed = _ensure_permaticker(renamed, tickers_map)
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                _parse_date_col("date").alias("date"),
                pl.col("action").cast(pl.String).str.to_lowercase(),
            ]
        )
        ev_ts = out["date"].cast(pl.Datetime("us", "UTC"))
        if "lastupdated" in renamed.columns:
            lu = renamed.select(_parse_date_col("lastupdated")).to_series()
            avail_ts = _date_to_t_plus_1_open_series(lu)
        else:
            avail_ts = _date_to_decision_ts_series(out["date"])
        out = out.with_columns(
            [
                ev_ts.alias("event_time"),
                pl.max_horizontal(avail_ts, ev_ts).alias("available_time"),
            ]
        )
        return out.select(list(SP500_COLUMNS)).sort(["date", "permaticker"])

    @staticmethod
    def normalize_actions(
        df: pl.DataFrame,
        tickers_map: dict[str, int] | None = None,
    ) -> pl.DataFrame:
        renamed = df.rename({c: c.lower() for c in df.columns})
        renamed = _ensure_permaticker(renamed, tickers_map)
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                _parse_date_col("date").alias("date"),
                pl.col("action").cast(pl.String).str.to_lowercase(),
                (
                    pl.col("value").cast(pl.Float64) if "value" in renamed.columns else pl.lit(1.0)
                ).alias("value"),
            ]
        )
        ts = _date_to_decision_ts_series(out["date"])
        out = out.with_columns([ts.alias("event_time"), ts.alias("available_time")])
        return out.select(list(ACTION_COLUMNS)).sort(["date", "permaticker"])

    @staticmethod
    def normalize_events(
        df: pl.DataFrame,
        tickers_map: dict[str, int] | None = None,
        *,
        tickers_history: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        renamed = df.rename({c: c.lower() for c in df.columns})
        date_col = "date" if "date" in renamed.columns else "eventdate"
        if date_col != "date" and date_col in renamed.columns:
            renamed = renamed.rename({date_col: "date"})
        if "date" in renamed.columns:
            renamed = renamed.with_columns(_parse_date_col("date").alias("date"))
        renamed = _ensure_permaticker(
            renamed,
            tickers_map,
            tickers_history=tickers_history,
            date_col="date",
        )
        text_col = "event_text" if "event_text" in renamed.columns else None
        if text_col is None:
            for candidate in ("eventtext", "text", "headline"):
                if candidate in renamed.columns:
                    text_col = candidate
                    break
        code_col = "eventcodes" if "eventcodes" in renamed.columns else None
        if code_col is None:
            for candidate in ("eventcode", "code"):
                if candidate in renamed.columns:
                    code_col = candidate
                    break
        out = renamed.with_columns(
            [
                pl.col("permaticker").cast(pl.Int64),
                pl.col("ticker").cast(pl.String),
                (
                    pl.col(code_col).cast(pl.String)
                    if code_col is not None
                    else pl.lit("8K")
                ).alias("eventcodes"),
                (
                    pl.col(text_col).cast(pl.String)
                    if text_col is not None
                    else pl.lit("")
                ).alias("event_text"),
            ]
        )
        ts = _date_to_decision_ts_series(out["date"])
        avail = _date_to_t_plus_1_open_series(out["date"])
        out = out.with_columns(
            [
                ts.alias("event_time"),
                pl.max_horizontal(avail, ts).alias("available_time"),
            ]
        )
        return out.select(list(EVENT_COLUMNS)).sort(["date", "permaticker"])

    def normalize(
        self,
        table_code: str,
        df: pl.DataFrame,
        *,
        tickers_map: dict[str, int] | None = None,
        tickers_history: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        code = table_code.upper()
        if code in ("SEP", "SFP"):
            return self.normalize_prices(
                df, tickers_map=tickers_map, tickers_history=tickers_history
            )
        if code == "SF1":
            return self.normalize_fundamentals(
                df, tickers_map=tickers_map, tickers_history=tickers_history
            )
        if code == "SP500":
            return self.normalize_sp500(df, tickers_map=tickers_map)
        if code == "ACTIONS":
            return self.normalize_actions(df, tickers_map=tickers_map)
        if code == "TICKERS":
            return self.normalize_tickers(df)
        if code == "EVENTS":
            return self.normalize_events(
                df, tickers_map=tickers_map, tickers_history=tickers_history
            )
        raise ValueError(f"Unsupported Sharadar table code: {table_code!r}")

    def ingest_file(
        self,
        table_code: str,
        path: Path | str,
        *,
        tickers_map: dict[str, int] | None = None,
        store: PITStore | None = None,
    ) -> pl.DataFrame:
        """Read a bulk Sharadar `.zip`, `.parquet`, or `.csv` export and normalize it."""
        fpath = Path(path)
        raw_df = self._read_bulk_file(fpath)
        history = None
        if store is not None and store.has_table(TABLE_TICKERS):
            history = store.read_raw_table(TABLE_TICKERS)
        normalized = self.normalize(
            table_code,
            raw_df,
            tickers_map=tickers_map,
            tickers_history=history,
        )
        if store is not None:
            self._write_normalized(store, table_code, normalized)
        return normalized

    @staticmethod
    def _write_normalized(store: PITStore, table_code: str, normalized: pl.DataFrame) -> None:
        """Persist a normalized table, merging SEP/SFP prices and appending ticker history."""
        code = table_code.upper()
        dest_name = TABLE_ROUTING[code]
        if normalized.is_empty():
            return
        if code in ("SEP", "SFP") and store.has_table(dest_name):
            existing = store.read_raw_table(dest_name)
            normalized = (
                pl.concat([existing, normalized], how="vertical")
                .unique(subset=["permaticker", "date"], keep="last")
                .sort(["date", "permaticker"])
            )
        elif code == "TICKERS" and store.has_table(dest_name):
            existing = store.read_raw_table(dest_name)
            normalized = (
                pl.concat([existing, normalized], how="vertical")
                .unique(subset=["permaticker", "available_time"], keep="last")
                .sort(["permaticker", "available_time"])
            )
        elif code in ("EVENTS", "ACTIONS", "SP500", "SF1") and store.has_table(dest_name):
            existing = store.read_raw_table(dest_name)
            key = {
                "EVENTS": ["permaticker", "date", "eventcodes", "available_time"],
                "ACTIONS": ["permaticker", "date", "action", "available_time"],
                "SP500": ["permaticker", "date", "action", "available_time"],
                "SF1": ["permaticker", "dimension", "datekey", "available_time"],
            }[code]
            normalized = pl.concat([existing, normalized], how="vertical").unique(
                subset=key, keep="last"
            )
        store.write_table(dest_name, normalized)

    @staticmethod
    def _read_bulk_file(path: Path) -> pl.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return pl.read_parquet(path)
        if suffix == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                if not members:
                    raise ValueError(f"ZIP archive {path} is empty.")
                member = members[0]
                data = zf.read(member)
                if member.lower().endswith(".parquet"):
                    return pl.read_parquet(io.BytesIO(data))
                return pl.read_csv(io.BytesIO(data), try_parse_dates=False)
        return pl.read_csv(path, try_parse_dates=False)

    def fetch_table_api(
        self,
        table_code: str,
        *,
        params: dict[str, Any] | None = None,
        tickers_map: dict[str, int] | None = None,
        store: PITStore | None = None,
        client: httpx.Client | None = None,
        max_pages: int = 100,
    ) -> pl.DataFrame:
        """Poll the Nasdaq Data Link / Sharadar Datatables API with cursor pagination."""
        if not self.api_key:
            raise ValueError("SharadarIngestor requires `api_key` to call the Sharadar API.")
        code = table_code.upper()
        url = f"{self.base_url}/{code}.json"
        base_params: dict[str, Any] = {"api_key": self.api_key, **(params or {})}

        frames: list[pl.DataFrame] = []
        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        try:
            cursor_id: str | None = None
            for _ in range(max_pages):
                req_params = dict(base_params)
                if cursor_id:
                    req_params["qopts.cursor_id"] = cursor_id
                resp = http.get(url, params=req_params)
                resp.raise_for_status()
                payload = resp.json()
                datatable = payload.get("datatable", {})
                columns = [c["name"] for c in datatable.get("columns", [])]
                rows = datatable.get("data", [])
                if columns and rows:
                    frames.append(pl.DataFrame(rows, schema=columns, orient="row"))
                cursor_id = (payload.get("meta") or {}).get("next_cursor_id")
                if not cursor_id:
                    break
        finally:
            if owns_client:
                http.close()

        if not frames:
            return pl.DataFrame()
        raw_df = pl.concat(frames, how="vertical_relaxed")
        history = None
        if store is not None and store.has_table(TABLE_TICKERS):
            history = store.read_raw_table(TABLE_TICKERS)
        normalized = self.normalize(
            code,
            raw_df,
            tickers_map=tickers_map,
            tickers_history=history,
        )
        if store is not None:
            self._write_normalized(store, code, normalized)
        return normalized

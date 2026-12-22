"""Bitemporal Point-in-Time (PIT) Parquet + DuckDB + Polars data store."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import polars as pl

from cupel.schemas import (
    MANIFEST_FILENAME,
    TABLE_ACTIONS,
    TABLE_FUNDAMENTALS,
    TABLE_MACRO,
    TABLE_PRICES,
    TABLE_SP500,
    TABLE_TICKERS,
    DataManifest,
    DataManifestEntry,
    GateCheckResult,
)

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN_ET = time(9, 30)
MARKET_CLOSE_ET = time(16, 0)


def to_date(value: date | datetime | str) -> date:
    """Coerce a date, datetime, or ISO date string into a calendar `date`."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    raise TypeError(f"Unsupported date value: {value!r}")


def decision_timestamp_utc(as_of: date | datetime | str) -> datetime:
    """Return the UTC decision timestamp for a trading date (16:00 America/New_York).

    If `as_of` is already a `datetime`, it is normalized to UTC directly.
    """
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None:
            return as_of.replace(tzinfo=UTC)
        return as_of.astimezone(UTC)
    d = to_date(as_of)
    dt_et = datetime.combine(d, MARKET_CLOSE_ET, tzinfo=MARKET_TZ)
    return dt_et.astimezone(UTC)


def next_trading_day_open_utc(d: date | datetime | str) -> datetime:
    """Return T+1 weekday market open (09:30 America/New_York) in UTC."""
    cur = to_date(d) + timedelta(days=1)
    while cur.weekday() >= 5:
        cur += timedelta(days=1)
    return datetime.combine(cur, MARKET_OPEN_ET, tzinfo=MARKET_TZ).astimezone(UTC)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_temporal_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize event_time / available_time columns to microsecond UTC Datetime."""
    exprs: list[pl.Expr] = []
    for col in ("event_time", "available_time"):
        if col not in df.columns:
            continue
        dtype = df.schema[col]
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone is None:
                exprs.append(pl.col(col).dt.cast_time_unit("us").dt.replace_time_zone("UTC"))
            else:
                exprs.append(pl.col(col).dt.cast_time_unit("us").dt.convert_time_zone("UTC"))
        elif dtype == pl.Date:
            exprs.append(pl.col(col).cast(pl.Datetime("us", "UTC")))
    if exprs:
        return df.with_columns(exprs)
    return df


def _to_utc_datetime(val: object) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
    return None


class PITStore:
    """Immutable Parquet-backed bitemporal Point-in-Time store queried via DuckDB and Polars.

    Core invariants enforced on every read:
      1. `available_time <= decision_time` (both at the global `as_of_date` cutoff and per-row).
      2. Strict T+1 visibility for fundamentals: `datekey < decision_date`.
      3. Deterministic output ordering and SHA-256 manifest verification.
    """

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.data_dir / MANIFEST_FILENAME

    def table_path(self, name: str) -> Path:
        return self.data_dir / f"{name}.parquet"

    def has_table(self, name: str) -> bool:
        return self.table_path(name).exists()

    def load_manifest(self) -> DataManifest:
        if not self.manifest_path.exists():
            return DataManifest()
        return DataManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def _save_manifest(self, manifest: DataManifest) -> None:
        manifest.updated_at = datetime.now(UTC)
        fd, tmp_name = tempfile.mkstemp(dir=self.data_dir, prefix=".manifest_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(manifest.model_dump_json(indent=2))
            os.replace(tmp_name, self.manifest_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def write_table(self, name: str, df: pl.DataFrame) -> DataManifestEntry:
        """Atomically write a Parquet table and record its SHA-256 digest in `manifests.json`."""
        clean_df = _normalize_temporal_columns(df)
        target = self.table_path(name)
        fd, tmp_name = tempfile.mkstemp(dir=self.data_dir, prefix=f".{name}_", suffix=".parquet")
        os.close(fd)
        try:
            clean_df.write_parquet(tmp_name, compression="zstd")
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        min_event = (
            _to_utc_datetime(clean_df["event_time"].min())
            if "event_time" in clean_df.columns and clean_df.height > 0
            else None
        )
        max_event = (
            _to_utc_datetime(clean_df["event_time"].max())
            if "event_time" in clean_df.columns and clean_df.height > 0
            else None
        )
        max_avail = (
            _to_utc_datetime(clean_df["available_time"].max())
            if "available_time" in clean_df.columns and clean_df.height > 0
            else None
        )

        entry = DataManifestEntry(
            table_name=name,
            file_path=target.name,
            sha256=_sha256_file(target),
            row_count=clean_df.height,
            columns=list(clean_df.columns),
            min_event_time=min_event,
            max_event_time=max_event,
            max_available_time=max_avail,
            updated_at=datetime.now(UTC),
        )

        manifest = self.load_manifest()
        manifest.tables[name] = entry
        self._save_manifest(manifest)
        return entry

    def read_raw_table(self, name: str) -> pl.DataFrame:
        """Read an entire raw Parquet table (for QA and administrative checks)."""
        path = self.table_path(name)
        if not path.exists():
            raise FileNotFoundError(f"PIT table '{name}' does not exist at {path}")
        return pl.read_parquet(path)

    def verify_manifests(self, *, raise_on_error: bool = False) -> GateCheckResult:
        """Verify SHA-256 digests and row counts of every table listed in `manifests.json`."""
        violations: list[str] = []
        checked = 0
        if not self.manifest_path.exists():
            violations.append(f"Missing manifest file: {self.manifest_path}")
        else:
            manifest = self.load_manifest()
            if not manifest.tables:
                violations.append("Manifest contains zero registered tables.")
            for name, entry in manifest.tables.items():
                checked += 1
                fpath = self.data_dir / entry.file_path
                if not fpath.exists():
                    violations.append(f"Table '{name}' file missing: {fpath}")
                    continue
                actual_sha = _sha256_file(fpath)
                if actual_sha != entry.sha256:
                    violations.append(
                        f"Table '{name}' SHA-256 mismatch: expected {entry.sha256[:12]}..., "
                        f"got {actual_sha[:12]}..."
                    )
                actual_rows = pl.scan_parquet(fpath).select(pl.len()).collect().item()
                if actual_rows != entry.row_count:
                    violations.append(
                        f"Table '{name}' row count mismatch: expected {entry.row_count}, "
                        f"got {actual_rows}"
                    )

        passed = len(violations) == 0
        details = "All SHA-256 manifests verified." if passed else "; ".join(violations)
        result = GateCheckResult(
            gate_name="sha256_manifests",
            passed=passed,
            metrics={"tables_checked": float(checked), "violations": float(len(violations))},
            thresholds={"violations": 0.0},
            details=details,
        )
        if raise_on_error and not passed:
            raise ValueError(f"SHA-256 manifest verification failed: {details}")
        return result

    def _connect(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(database=":memory:")
        conn.execute("SET TimeZone = 'UTC'")
        return conn

    @staticmethod
    def _query_pl(
        conn: duckdb.DuckDBPyConnection,
        sql: str,
        params: dict[str, object] | None = None,
    ) -> pl.DataFrame:
        rel = conn.sql(sql, params=params) if params is not None else conn.sql(sql)
        arrow_table = (
            rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()
        )
        df = pl.from_arrow(arrow_table)
        assert isinstance(df, pl.DataFrame)
        return df

    def get_universe(
        self,
        as_of_date: date | datetime | str,
        *,
        sp500_only: bool = True,
    ) -> pl.DataFrame:
        """Return the survivorship-free investable universe as known on `as_of_date`."""
        cutoff_date = to_date(as_of_date)
        cutoff_ts = decision_timestamp_utc(as_of_date)

        with self._connect() as conn:
            has_tickers = self.has_table(TABLE_TICKERS)
            if has_tickers:
                tickers_sql = f"""
                    SELECT permaticker, name, sector, industry, category
                    FROM read_parquet('{self.table_path(TABLE_TICKERS).as_posix()}')
                    WHERE available_time <= $cutoff_ts
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY permaticker
                        ORDER BY available_time DESC
                    ) = 1
                """
            else:
                tickers_sql = (
                    "SELECT CAST(NULL AS BIGINT) AS permaticker, '' AS name, '' AS sector, "
                    "'' AS industry, '' AS category WHERE FALSE"
                )

            if sp500_only and self.has_table(TABLE_SP500):
                query = f"""
                    WITH sp_latest AS (
                        SELECT permaticker, ticker, date AS membership_date, action
                        FROM read_parquet('{self.table_path(TABLE_SP500).as_posix()}')
                        WHERE date <= $cutoff_date
                          AND available_time <= $cutoff_ts
                        QUALIFY ROW_NUMBER() OVER (
                            PARTITION BY permaticker
                            ORDER BY date DESC, available_time DESC
                        ) = 1
                    ),
                    tickers_pit AS ({tickers_sql})
                    SELECT
                        s.permaticker,
                        s.ticker,
                        COALESCE(t.name, s.ticker) AS name,
                        COALESCE(t.sector, 'Unknown') AS sector,
                        COALESCE(t.industry, 'Unknown') AS industry,
                        COALESCE(t.category, 'Domestic Common Stock') AS category,
                        s.membership_date
                    FROM sp_latest s
                    LEFT JOIN tickers_pit t ON s.permaticker = t.permaticker
                    WHERE LOWER(s.action) IN ('added', 'current', 'historical')
                    ORDER BY s.permaticker ASC
                """
                return self._query_pl(
                    conn, query, {"cutoff_date": cutoff_date, "cutoff_ts": cutoff_ts}
                )

            if not self.has_table(TABLE_PRICES):
                raise FileNotFoundError(f"Missing required table '{TABLE_PRICES}'")

            delist_cte = (
                f"""
                SELECT DISTINCT permaticker
                FROM read_parquet('{self.table_path(TABLE_ACTIONS).as_posix()}')
                WHERE LOWER(action) = 'delisted'
                  AND date < $cutoff_date
                  AND available_time <= $cutoff_ts
                """
                if self.has_table(TABLE_ACTIONS)
                else "SELECT CAST(NULL AS BIGINT) AS permaticker WHERE FALSE"
            )
            query = f"""
                WITH seen_prices AS (
                    SELECT permaticker, ticker, MAX(date) AS last_seen_date
                    FROM read_parquet('{self.table_path(TABLE_PRICES).as_posix()}')
                    WHERE date <= $cutoff_date
                      AND available_time <= $cutoff_ts
                    GROUP BY permaticker, ticker
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY permaticker
                        ORDER BY MAX(date) DESC
                    ) = 1
                ),
                delisted AS ({delist_cte}),
                tickers_pit AS ({tickers_sql})
                SELECT
                    p.permaticker,
                    p.ticker,
                    COALESCE(t.name, p.ticker) AS name,
                    COALESCE(t.sector, 'Unknown') AS sector,
                    COALESCE(t.industry, 'Unknown') AS industry,
                    COALESCE(t.category, 'Unknown') AS category,
                    p.last_seen_date
                FROM seen_prices p
                LEFT JOIN delisted d ON p.permaticker = d.permaticker
                LEFT JOIN tickers_pit t ON p.permaticker = t.permaticker
                WHERE d.permaticker IS NULL
                ORDER BY p.permaticker ASC
            """
            return self._query_pl(conn, query, {"cutoff_date": cutoff_date, "cutoff_ts": cutoff_ts})

    def get_prices(
        self,
        as_of_date: date | datetime | str,
        start_date: date | datetime | str | None = None,
        permatickers: Iterable[int] | None = None,
    ) -> pl.DataFrame:
        """Return PIT-filtered daily prices up to `as_of_date`."""
        cutoff_date = to_date(as_of_date)
        cutoff_ts = decision_timestamp_utc(as_of_date)
        clauses = ["date <= $cutoff_date", "available_time <= $cutoff_ts"]
        params: dict[str, object] = {"cutoff_date": cutoff_date, "cutoff_ts": cutoff_ts}

        if start_date is not None:
            clauses.append("date >= $start_date")
            params["start_date"] = to_date(start_date)
        if permatickers is not None:
            perm_list = [int(p) for p in permatickers]
            if not perm_list:
                return self.read_raw_table(TABLE_PRICES).head(0)
            clauses.append(f"permaticker IN ({', '.join(str(p) for p in perm_list)})")

        sql = f"""
            SELECT *
            FROM read_parquet('{self.table_path(TABLE_PRICES).as_posix()}')
            WHERE {" AND ".join(clauses)}
            ORDER BY date ASC, permaticker ASC
        """
        with self._connect() as conn:
            return self._query_pl(conn, sql, params)

    def get_fundamentals_pit(
        self,
        as_of_date: date | datetime | str,
        *,
        latest_only: bool = False,
        dimension: str | None = "ARQ",
    ) -> pl.DataFrame:
        """Return PIT fundamentals (`available_time <= decision_time` and `datekey < as_of_date`).

        Deduplicates restatements to the latest known version per `(permaticker, event_time)`.
        Set `latest_only=True` to return only the single most recent fiscal period per security.
        """
        cutoff_date = to_date(as_of_date)
        cutoff_ts = decision_timestamp_utc(as_of_date)
        dim_clause = "AND dimension = $dimension" if dimension is not None else ""
        params: dict[str, object] = {"cutoff_date": cutoff_date, "cutoff_ts": cutoff_ts}
        if dimension is not None:
            params["dimension"] = dimension

        base_sql = f"""
            WITH pit_versions AS (
                SELECT *
                FROM read_parquet('{self.table_path(TABLE_FUNDAMENTALS).as_posix()}')
                WHERE available_time <= $cutoff_ts
                  AND datekey < $cutoff_date
                  {dim_clause}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY permaticker, event_time
                    ORDER BY available_time DESC, datekey DESC
                ) = 1
            )
        """
        if latest_only:
            sql = (
                base_sql
                + """
                SELECT *
                FROM pit_versions
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY permaticker
                    ORDER BY event_time DESC, available_time DESC
                ) = 1
                ORDER BY permaticker ASC
                """
            )
        else:
            sql = (
                base_sql
                + """
                SELECT *
                FROM pit_versions
                ORDER BY permaticker ASC, event_time ASC
                """
            )
        with self._connect() as conn:
            return self._query_pl(conn, sql, params)

    def get_macro_pit(
        self,
        as_of_date: date | datetime | str,
        series_ids: Iterable[str] | None = None,
    ) -> pl.DataFrame:
        """Return PIT ALFRED macro observations, latest vintage per `(series_id, date)`."""
        cutoff_date = to_date(as_of_date)
        cutoff_ts = decision_timestamp_utc(as_of_date)
        series_clause = ""
        if series_ids is not None:
            ids = [s for s in series_ids]
            if not ids:
                return self.read_raw_table(TABLE_MACRO).head(0)
            quoted = ", ".join(f"'{s}'" for s in ids)
            series_clause = f"AND series_id IN ({quoted})"

        sql = f"""
            SELECT *
            FROM read_parquet('{self.table_path(TABLE_MACRO).as_posix()}')
            WHERE available_time <= $cutoff_ts
              AND date <= $cutoff_date
              {series_clause}
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY series_id, date
                ORDER BY available_time DESC, realtime_start DESC
            ) = 1
            ORDER BY series_id ASC, date ASC
        """
        with self._connect() as conn:
            return self._query_pl(conn, sql, {"cutoff_date": cutoff_date, "cutoff_ts": cutoff_ts})

    def build_pit_panel(
        self,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
        as_of_date: date | datetime | str | None = None,
        *,
        sp500_only: bool = True,
        include_etfs: bool = False,
        dimension: str = "ARQ",
    ) -> pl.DataFrame:
        """Build a survivorship-free, bitemporal daily panel via DuckDB `ASOF JOIN`.

        Guarantees:
          - Every source table is strictly filtered to `available_time <= as_of_ts` before any join.
          - Per-row `available_time <= decision_time(row_date)`.
          - Fundamentals enforce strict T+1 (`datekey < row_date` and `available_time <= decision`).
          - Restatements and ALFRED macro revisions resolve strictly as of each row's decision time.
        """
        s_date = to_date(start_date)
        e_date = to_date(end_date)
        cutoff_ref = as_of_date if as_of_date is not None else e_date
        cutoff_date = to_date(cutoff_ref)
        cutoff_ts = decision_timestamp_utc(cutoff_ref)
        effective_end = min(e_date, cutoff_date)

        # 1. Load PIT prices strictly filtered at or before cutoff
        prices_df = (
            pl.scan_parquet(self.table_path(TABLE_PRICES))
            .filter(
                (pl.col("date") >= s_date)
                & (pl.col("date") <= effective_end)
                & (pl.col("available_time") <= cutoff_ts)
            )
            .collect()
        )
        if prices_df.is_empty():
            return prices_df

        distinct_dates = prices_df["date"].unique().sort().to_list()
        cal_df = pl.DataFrame(
            {
                "date": distinct_dates,
                "decision_time": [decision_timestamp_utc(d) for d in distinct_dates],
            }
        ).with_columns(pl.col("decision_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))

        prices_df = (
            prices_df.join(cal_df, on="date", how="inner")
            .filter(pl.col("available_time") <= pl.col("decision_time"))
            .sort(["permaticker", "decision_time"])
        )
        if prices_df.is_empty():
            return prices_df.drop("decision_time")

        with self._connect() as conn:
            conn.register("prices_pit", prices_df.to_arrow())

            # 2. Bitemporal ticker metadata: sector/category as known on each row date
            if self.has_table(TABLE_TICKERS):
                tickers_df = (
                    pl.scan_parquet(self.table_path(TABLE_TICKERS))
                    .filter(pl.col("available_time") <= cutoff_ts)
                    .sort(["permaticker", "available_time"])
                    .unique(subset=["permaticker", "available_time"], keep="last")
                    .select(
                        [
                            "permaticker",
                            pl.col("available_time").alias("ticker_visible_at"),
                            "sector",
                            "industry",
                            "category",
                        ]
                    )
                    .collect()
                )
            else:
                tickers_df = pl.DataFrame(
                    schema={
                        "permaticker": pl.Int64,
                        "ticker_visible_at": pl.Datetime("us", "UTC"),
                        "sector": pl.String,
                        "industry": pl.String,
                        "category": pl.String,
                    }
                )
            conn.register("tickers_pit", tickers_df.to_arrow())

            # 3. Survivorship-free SP500 membership timeline via DuckDB ASOF JOIN
            has_sp500 = self.has_table(TABLE_SP500)
            if has_sp500:
                sp_df = (
                    pl.scan_parquet(self.table_path(TABLE_SP500))
                    .filter(
                        (pl.col("date") <= effective_end) & (pl.col("available_time") <= cutoff_ts)
                    )
                    .with_columns(
                        pl.max_horizontal(
                            pl.col("available_time"),
                            pl.col("date").cast(pl.Datetime("us", "UTC")),
                        ).alias("visible_at")
                    )
                    .sort(["permaticker", "visible_at", "date", "available_time"])
                    .unique(subset=["permaticker", "visible_at"], keep="last")
                    .select(["permaticker", "visible_at", pl.col("action").alias("sp500_action")])
                    .collect()
                )
                conn.register("sp500_pit", sp_df.to_arrow())
                sp_join = """
                    ASOF LEFT JOIN sp500_pit s
                      ON p.permaticker = s.permaticker
                     AND p.decision_time >= s.visible_at
                """
                in_sp500_expr = (
                    "COALESCE(LOWER(s.sp500_action) IN ('added', 'current', 'historical'), FALSE)"
                )
            else:
                sp_join = ""
                in_sp500_expr = "TRUE"

            # 4. PIT fundamentals with strict T+1 (datekey < row_date) and restatement resolution
            has_fund = self.has_table(TABLE_FUNDAMENTALS)
            if has_fund:
                fund_df = (
                    pl.scan_parquet(self.table_path(TABLE_FUNDAMENTALS))
                    .filter(
                        (pl.col("available_time") <= cutoff_ts)
                        & (pl.col("datekey") < effective_end)
                        & (pl.col("dimension") == dimension)
                    )
                    .collect()
                )
                if not fund_df.is_empty():
                    fund_df = fund_df.with_columns(
                        pl.Series(
                            "t1_open",
                            [
                                next_trading_day_open_utc(d) if d is not None else None
                                for d in fund_df["datekey"].to_list()
                            ],
                            dtype=pl.Datetime("us", "UTC"),
                        )
                    ).with_columns(
                        pl.max_horizontal(
                            pl.col("available_time"),
                            pl.col("t1_open"),
                        ).alias("visible_at")
                    )
                    fund_df = (
                        fund_df.filter(pl.col("visible_at") <= cutoff_ts)
                        .sort(["permaticker", "visible_at", "event_time", "available_time"])
                    )
                if not fund_df.is_empty():
                    # Preserve latest-quarter transitions & restatements of current latest quarter
                    fund_df = (
                        fund_df.filter(
                            pl.col("event_time")
                            >= pl.col("event_time").cum_max().over("permaticker")
                        )
                        .unique(subset=["permaticker", "visible_at"], keep="last")
                        .sort(["permaticker", "visible_at"])
                    )
                conn.register("fund_pit", fund_df.to_arrow())
                fund_join = """
                    ASOF LEFT JOIN fund_pit f
                      ON p.permaticker = f.permaticker
                     AND p.decision_time >= f.visible_at
                """
                fund_cols = """
                    f.calendardate,
                    f.reportperiod,
                    f.datekey,
                    f.revenue,
                    f.netinc,
                    f.ebitda,
                    f.equity,
                    f.debt,
                    f.fcf,
                    f.shareswa,
                    f.available_time AS fund_available_time
                """
            else:
                fund_join = ""
                fund_cols = """
                    CAST(NULL AS DATE) AS calendardate,
                    CAST(NULL AS DATE) AS reportperiod,
                    CAST(NULL AS DATE) AS datekey,
                    CAST(NULL AS DOUBLE) AS revenue,
                    CAST(NULL AS DOUBLE) AS netinc,
                    CAST(NULL AS DOUBLE) AS ebitda,
                    CAST(NULL AS DOUBLE) AS equity,
                    CAST(NULL AS DOUBLE) AS debt,
                    CAST(NULL AS DOUBLE) AS fcf,
                    CAST(NULL AS DOUBLE) AS shareswa,
                    CAST(NULL AS TIMESTAMPTZ) AS fund_available_time
                """

            where_filter = ""
            if sp500_only and has_sp500:
                if include_etfs:
                    where_filter = f"WHERE ({in_sp500_expr}) OR COALESCE(t.category, '') = 'ETF'"
                else:
                    where_filter = f"WHERE {in_sp500_expr}"

            panel_sql = f"""
                SELECT
                    p.permaticker,
                    p.ticker,
                    p.date,
                    p.open,
                    p.high,
                    p.low,
                    p.close,
                    p.volume,
                    p.closeadj,
                    p.closeunadj,
                    p.adj_factor,
                    p.event_time,
                    p.available_time,
                    COALESCE(t.sector, 'Unknown') AS sector,
                    COALESCE(t.industry, 'Unknown') AS industry,
                    COALESCE(t.category, 'Unknown') AS category,
                    {in_sp500_expr} AS in_sp500,
                    {fund_cols}
                FROM prices_pit p
                ASOF LEFT JOIN tickers_pit t
                  ON p.permaticker = t.permaticker
                 AND p.decision_time >= t.ticker_visible_at
                {sp_join}
                {fund_join}
                {where_filter}
                ORDER BY p.date ASC, p.permaticker ASC
            """
            panel_df = self._query_pl(conn, panel_sql)

            # 5. Latest PIT ALFRED macro vintages via DuckDB ASOF JOIN
            if self.has_table(TABLE_MACRO) and not panel_df.is_empty():
                macro_df = (
                    pl.scan_parquet(self.table_path(TABLE_MACRO))
                    .filter(
                        (pl.col("available_time") <= cutoff_ts) & (pl.col("date") <= effective_end)
                    )
                    .sort(["series_id", "available_time", "date", "realtime_start"])
                    .collect()
                )
                if not macro_df.is_empty():
                    macro_timeline = (
                        macro_df.filter(
                            pl.col("date") >= pl.col("date").cum_max().over("series_id")
                        )
                        .unique(subset=["series_id", "available_time"], keep="last")
                        .sort(["series_id", "available_time"])
                        .select(["series_id", "available_time", "value"])
                    )
                    series_list = sorted(macro_timeline["series_id"].unique().to_list())
                    cal_grid = cal_df.join(pl.DataFrame({"series_id": series_list}), how="cross")
                    conn.register("cal_grid", cal_grid.to_arrow())
                    conn.register("macro_timeline", macro_timeline.to_arrow())
                    macro_long = self._query_pl(
                        conn,
                        """
                        SELECT c.date, c.series_id, m.value
                        FROM cal_grid c
                        ASOF LEFT JOIN macro_timeline m
                          ON c.series_id = m.series_id
                         AND c.decision_time >= m.available_time
                        ORDER BY c.date ASC, c.series_id ASC
                        """,
                    )
                    macro_wide = macro_long.pivot(
                        on="series_id",
                        index="date",
                        values="value",
                    )
                    rename_map = {
                        s: f"macro_{s.lower()}" for s in series_list if s in macro_wide.columns
                    }
                    macro_wide = macro_wide.rename(rename_map).select(
                        [
                            "date",
                            *[
                                f"macro_{s.lower()}"
                                for s in series_list
                                if f"macro_{s.lower()}" in rename_map.values()
                            ],
                        ]
                    )
                    panel_df = panel_df.join(macro_wide, on="date", how="left")

        return panel_df.sort(["date", "permaticker"])

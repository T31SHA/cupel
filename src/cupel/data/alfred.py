"""ALFRED (Archival FRED) vintage macro ingestion with local Parquet caching."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from cupel.data.pit_store import PITStore, to_date
from cupel.schemas import DEFAULT_MACRO_SERIES, MACRO_COLUMNS, TABLE_MACRO

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
MACRO_RELEASE_TIME_UTC = time(13, 30)  # 08:30 ET standard BLS/BEA macro release time


class AlfredIngestor:
    """Fetches true vintage/as-reported macro series from the FRED/ALFRED API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = FRED_OBSERVATIONS_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def normalize_observations(
        series_id: str,
        observations: list[dict[str, Any]],
    ) -> pl.DataFrame:
        """Normalize raw ALFRED JSON observation records into bitemporal `MACRO_COLUMNS`."""
        records: list[dict[str, Any]] = []
        for row in observations:
            raw_val = row.get("value")
            if raw_val in (None, "", "."):
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            obs_date = to_date(row["date"])
            rt_start = to_date(row.get("realtime_start", row["date"]))
            event_ts = datetime.combine(obs_date, time(0, 0), tzinfo=UTC)
            avail_ts = datetime.combine(rt_start, MACRO_RELEASE_TIME_UTC, tzinfo=UTC)
            if avail_ts < event_ts:
                avail_ts = event_ts
            records.append(
                {
                    "series_id": series_id,
                    "date": obs_date,
                    "value": val,
                    "realtime_start": rt_start,
                    "event_time": event_ts,
                    "available_time": avail_ts,
                }
            )

        if not records:
            return pl.DataFrame(
                schema={
                    "series_id": pl.String,
                    "date": pl.Date,
                    "value": pl.Float64,
                    "realtime_start": pl.Date,
                    "event_time": pl.Datetime("us", "UTC"),
                    "available_time": pl.Datetime("us", "UTC"),
                }
            )

        return (
            pl.DataFrame(records)
            .with_columns(
                [
                    pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                    pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                ]
            )
            .select(list(MACRO_COLUMNS))
            .unique(subset=["series_id", "date", "realtime_start"], keep="last")
            .sort(["series_id", "date", "available_time"])
        )

    def fetch_series(
        self,
        series_id: str,
        *,
        realtime_start: date | str = "1990-01-01",
        realtime_end: date | str | None = None,
        observation_start: date | str | None = None,
        observation_end: date | str | None = None,
        client: httpx.Client | None = None,
    ) -> pl.DataFrame:
        """Fetch all ALFRED vintages for one FRED series via `realtime_start` / `realtime_end`."""
        if not self.api_key:
            raise ValueError("AlfredIngestor requires `api_key` (FRED API key) for live API calls.")

        rt_end = to_date(realtime_end) if realtime_end is not None else date.today()
        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "realtime_start": to_date(realtime_start).isoformat(),
            "realtime_end": rt_end.isoformat(),
            "output_type": 1,  # Observations by real-time period (full vintage history)
        }
        if observation_start is not None:
            params["observation_start"] = to_date(observation_start).isoformat()
        if observation_end is not None:
            params["observation_end"] = to_date(observation_end).isoformat()

        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        try:
            resp = http.get(self.base_url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                http.close()

        return self.normalize_observations(series_id, payload.get("observations", []))

    def ingest_json_file(
        self,
        path: Path | str,
        series_id: str,
        *,
        store: PITStore | None = None,
    ) -> pl.DataFrame:
        """Ingest a local ALFRED/FRED JSON fixture without calling the live API."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            observations = payload
        elif isinstance(payload, dict):
            observations = payload.get("observations", [])
        else:
            raise ValueError(f"Unsupported ALFRED fixture payload in {path}")
        normalized = self.normalize_observations(series_id, observations)
        if store is not None and not normalized.is_empty():
            frames = [normalized]
            if store.has_table(TABLE_MACRO):
                frames.insert(0, store.read_raw_table(TABLE_MACRO))
            combined = (
                pl.concat(frames, how="vertical")
                .unique(subset=["series_id", "date", "realtime_start"], keep="last")
                .sort(["series_id", "date", "available_time"])
            )
            store.write_table(TABLE_MACRO, combined)
            return combined
        return normalized

    def sync_to_store(
        self,
        store: PITStore,
        series_ids: Iterable[str] = DEFAULT_MACRO_SERIES,
        *,
        realtime_start: date | str = "1990-01-01",
        realtime_end: date | str | None = None,
        client: httpx.Client | None = None,
    ) -> pl.DataFrame:
        """Fetch ALFRED series and merge them into the store's cached `macro` Parquet table."""
        frames: list[pl.DataFrame] = []
        if store.has_table(TABLE_MACRO):
            frames.append(store.read_raw_table(TABLE_MACRO))

        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        try:
            for sid in series_ids:
                df = self.fetch_series(
                    sid,
                    realtime_start=realtime_start,
                    realtime_end=realtime_end,
                    client=http,
                )
                if not df.is_empty():
                    frames.append(df)
        finally:
            if owns_client:
                http.close()

        if not frames:
            return self.normalize_observations("EMPTY", [])

        combined = (
            pl.concat(frames, how="vertical")
            .unique(subset=["series_id", "date", "realtime_start"], keep="last")
            .sort(["series_id", "date", "available_time"])
        )
        store.write_table(TABLE_MACRO, combined)
        return combined

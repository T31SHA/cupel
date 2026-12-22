"""Track B: Climate & Geospatial ML Signals Mapped to Liquid Global/Africa-Linked ETFs."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from cupel.data.pit_store import decision_timestamp_utc, to_date
from cupel.schemas import TRACK_B_ETFS, AlphaPrediction

NASA_POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_POWER_PARAMETERS: tuple[str, ...] = (
    "PRECTOTCORR",
    "T2M_MAX",
    "ALLSKY_SFC_SW_DWN",
    "GWETTOP",
)
DEFAULT_PUBLICATION_LAG_DAYS = 3

TRACK_B_PERMATICKERS: dict[str, int] = {
    sym: 200001 + idx for idx, sym in enumerate(TRACK_B_ETFS, start=1)
}
def _next_session_date(ts: datetime | date) -> date:
    """Map a climate availability timestamp onto the next weekday session date."""
    d = ts.date() if isinstance(ts, datetime) else ts
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def map_track_b_geo_to_equities(geo_df: pl.DataFrame, equity_panel: pl.DataFrame) -> pl.DataFrame:
    """Map Track B climate scores onto equity sectors that exist in the traded panel."""
    if geo_df.is_empty() or equity_panel.is_empty():
        return geo_df.head(0)
    commodity = geo_df.filter(pl.col("ticker").is_in(["GLD", "DBC", "DBA"]))
    em = geo_df.filter(pl.col("ticker").is_in(["EZA", "AFK", "EWZ"]))
    commodity_daily = (
        commodity.group_by("date").agg(pl.col("score").mean().alias("score"))
        if not commodity.is_empty()
        else pl.DataFrame(schema={"date": pl.Date, "score": pl.Float64})
    )
    em_daily = (
        em.group_by("date").agg(pl.col("score").mean().alias("score"))
        if not em.is_empty()
        else pl.DataFrame(schema={"date": pl.Date, "score": pl.Float64})
    )
    names = equity_panel.select(["date", "ticker", "sector"]).unique()
    commodity_names = names.filter(pl.col("sector").is_in(["Energy", "Materials"]))
    em_names = names.filter(pl.col("sector").is_in(["Financials", "Industrials"]))
    frames: list[pl.DataFrame] = []
    if not commodity_daily.is_empty() and not commodity_names.is_empty():
        frames.append(commodity_names.join(commodity_daily, on="date", how="inner"))
    if not em_daily.is_empty() and not em_names.is_empty():
        frames.append(em_names.join(em_daily, on="date", how="inner"))
    if not frames:
        return geo_df.head(0)
    return (
        pl.concat(frames, how="vertical")
        .unique(subset=["date", "ticker"], keep="last")
        .select(["date", "ticker", "score"])
    )


TRACK_B_SECTORS: dict[str, str] = {
    "EZA": "Materials",
    "AFK": "Financials",
    "GLD": "Materials",
    "DBC": "Energy",
    "DBA": "Materials",
    "EWZ": "Financials",
}


class RegionSpec(BaseModel):
    """Curated climate-sensitive producing corridor mapped to liquid Track B ETFs."""

    model_config = ConfigDict(extra="forbid")

    region_id: str
    name: str
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    tickers: tuple[str, ...]
    commodity_focus: str
    # Stress sign: +1 bullish supply squeeze, -1 local equity drag
    stress_direction: dict[str, float]


REGIONS: dict[str, RegionSpec] = {
    "kenya_rift_valley": RegionSpec(
        region_id="kenya_rift_valley",
        name="Kenya Rift Valley (Tea, Coffee & Maize Corridor)",
        latitude=-0.30,
        longitude=36.07,
        tickers=("AFK", "DBA"),
        commodity_focus="East Africa agriculture (tea, coffee, maize)",
        stress_direction={"AFK": -1.0, "DBA": 1.0},
    ),
    "sa_highveld": RegionSpec(
        region_id="sa_highveld",
        name="South Africa Highveld (Maize & Mining Belt)",
        latitude=-26.20,
        longitude=28.04,
        tickers=("EZA", "GLD", "DBC"),
        commodity_focus="Southern Africa mining, power & grain corridor",
        stress_direction={"EZA": -1.0, "GLD": 0.6, "DBC": 0.8},
    ),
    "west_africa_belt": RegionSpec(
        region_id="west_africa_belt",
        name="West Africa Cocoa & Gold Belt (Ghana/Cote d'Ivoire)",
        latitude=6.69,
        longitude=-1.62,
        tickers=("AFK", "DBA", "GLD"),
        commodity_focus="West Africa cocoa & artisanal/industrial gold",
        stress_direction={"AFK": -0.8, "DBA": 1.0, "GLD": 0.7},
    ),
    "brazil_cerrado": RegionSpec(
        region_id="brazil_cerrado",
        name="Brazil Cerrado (Soy, Corn, Coffee & Sugar Belt)",
        latitude=-15.79,
        longitude=-47.88,
        tickers=("EWZ", "DBA", "DBC"),
        commodity_focus="Global soybean, coffee, corn & energy exports",
        stress_direction={"EWZ": -1.0, "DBA": 1.0, "DBC": 0.8},
    ),
}

CLIMATE_COLUMNS: tuple[str, ...] = (
    "region_id",
    "date",
    "latitude",
    "longitude",
    "precip_mm",
    "tmax_c",
    "solar_mj",
    "soil_moisture",
    "ndvi",
    "event_time",
    "available_time",
)


class NasaPowerClient:
    """Sync/async HTTP client for NASA POWER daily agro-climatology REST API with strict PIT lag."""

    def __init__(
        self,
        *,
        base_url: str = NASA_POWER_DAILY_URL,
        publication_lag_days: int = DEFAULT_PUBLICATION_LAG_DAYS,
        timeout_seconds: float = 30.0,
    ) -> None:
        if publication_lag_days < 0:
            raise ValueError("publication_lag_days must be >= 0")
        self.base_url = base_url
        self.publication_lag_days = publication_lag_days
        self.timeout_seconds = timeout_seconds

    def _build_params(
        self,
        region: RegionSpec,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
    ) -> dict[str, Any]:
        return {
            "parameters": ",".join(NASA_POWER_PARAMETERS),
            "community": "AG",
            "longitude": region.longitude,
            "latitude": region.latitude,
            "start": to_date(start_date).strftime("%Y%m%d"),
            "end": to_date(end_date).strftime("%Y%m%d"),
            "format": "JSON",
        }

    @staticmethod
    def normalize_response(
        region: RegionSpec,
        payload: dict[str, Any],
        *,
        publication_lag_days: int = DEFAULT_PUBLICATION_LAG_DAYS,
    ) -> pl.DataFrame:
        """Normalize NASA POWER JSON payload into bitemporal `CLIMATE_COLUMNS`."""
        params = payload.get("properties", {}).get("parameter", {})
        precip_map = params.get("PRECTOTCORR", {})
        tmax_map = params.get("T2M_MAX", {})
        solar_map = params.get("ALLSKY_SFC_SW_DWN", {})
        soil_map = params.get("GWETTOP", {})

        all_keys = sorted(
            set(precip_map.keys())
            | set(tmax_map.keys())
            | set(solar_map.keys())
            | set(soil_map.keys())
        )
        rows: list[dict[str, Any]] = []

        def _clean(val: Any) -> float | None:
            if val is None:
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return None if f <= -900.0 or not np.isfinite(f) else f

        lag = timedelta(days=publication_lag_days)
        for day_key in all_keys:
            if len(day_key) != 8 or not day_key.isdigit():
                continue
            obs_date = date(int(day_key[:4]), int(day_key[4:6]), int(day_key[6:8]))
            p_val = _clean(precip_map.get(day_key))
            t_val = _clean(tmax_map.get(day_key))
            s_val = _clean(solar_map.get(day_key))
            g_val = _clean(soil_map.get(day_key))
            if p_val is None and t_val is None and s_val is None and g_val is None:
                continue

            ev_ts = datetime.combine(obs_date, time(0, 0), tzinfo=UTC)
            avail_ts = ev_ts + lag
            # Vegetation greenness proxy when satellite NDVI is not separately merged
            ndvi_proxy = (
                float(np.clip(0.20 + 0.65 * g_val, 0.05, 0.92)) if g_val is not None else None
            )
            rows.append(
                {
                    "region_id": region.region_id,
                    "date": obs_date,
                    "latitude": region.latitude,
                    "longitude": region.longitude,
                    "precip_mm": p_val,
                    "tmax_c": t_val,
                    "solar_mj": s_val,
                    "soil_moisture": g_val,
                    "ndvi": ndvi_proxy,
                    "event_time": ev_ts,
                    "available_time": avail_ts,
                }
            )

        if not rows:
            return pl.DataFrame(
                schema={
                    "region_id": pl.String,
                    "date": pl.Date,
                    "latitude": pl.Float64,
                    "longitude": pl.Float64,
                    "precip_mm": pl.Float64,
                    "tmax_c": pl.Float64,
                    "solar_mj": pl.Float64,
                    "soil_moisture": pl.Float64,
                    "ndvi": pl.Float64,
                    "event_time": pl.Datetime("us", "UTC"),
                    "available_time": pl.Datetime("us", "UTC"),
                }
            )

        return (
            pl.DataFrame(rows)
            .with_columns(
                [
                    pl.col("date").cast(pl.Date),
                    pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                    pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                ]
            )
            .select(list(CLIMATE_COLUMNS))
            .sort(["region_id", "date"])
        )

    def fetch_region(
        self,
        region_or_id: str | RegionSpec,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
        *,
        client: httpx.Client | None = None,
    ) -> pl.DataFrame:
        """Synchronously fetch daily NASA POWER agro-climatology series for one region."""
        region = REGIONS[region_or_id] if isinstance(region_or_id, str) else region_or_id
        params = self._build_params(region, start_date, end_date)
        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        try:
            resp = http.get(self.base_url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                http.close()
        return self.normalize_response(
            region, payload, publication_lag_days=self.publication_lag_days
        )

    async def afetch_region(
        self,
        region_or_id: str | RegionSpec,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> pl.DataFrame:
        """Asynchronously fetch daily NASA POWER agro-climatology series for one region."""
        region = REGIONS[region_or_id] if isinstance(region_or_id, str) else region_or_id
        params = self._build_params(region, start_date, end_date)
        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            resp = await http.get(self.base_url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                await http.aclose()
        return self.normalize_response(
            region, payload, publication_lag_days=self.publication_lag_days
        )


def generate_synthetic_climate_grid(
    start_year: int = 2013,
    end_year: int = 2025,
    seed: int = 42,
    *,
    publication_lag_days: int = DEFAULT_PUBLICATION_LAG_DAYS,
) -> pl.DataFrame:
    """Generate a deterministic offline daily climate & NDVI grid with El Nino/drought shocks."""
    rng = np.random.default_rng(seed)
    all_dates = pl.date_range(
        date(start_year, 1, 1), date(end_year, 12, 31), interval="1d", eager=True
    )
    n_days = len(all_dates)
    doy = all_dates.dt.ordinal_day().to_numpy().astype(np.float64)
    years = all_dates.dt.year().to_numpy().astype(np.int32)
    months = all_dates.dt.month().to_numpy().astype(np.int32)

    # Shared El Nino / ENSO teleconnection cycle + major historical drought windows
    t_yr = years + (doy - 1.0) / 365.25
    enso_wave = (
        0.75 * np.sin(2.0 * np.pi * (t_yr - 2014.5) / 3.8)
        + 0.45 * np.cos(2.0 * np.pi * (t_yr - 2015.8) / 5.2)
    )
    el_nino_2015 = ((years == 2015) & (months >= 8)) | ((years == 2016) & (months <= 5))
    el_nino_2023 = ((years == 2023) & (months >= 7)) | ((years == 2024) & (months <= 4))
    enso_shock = enso_wave + np.where(el_nino_2015, 1.4, 0.0) + np.where(el_nino_2023, 1.2, 0.0)

    ev_series = all_dates.cast(pl.Datetime("us", "UTC")).alias("event_time")
    avail_series = (ev_series + timedelta(days=publication_lag_days)).alias("available_time")

    # Climatology baselines: (base_precip, rain_phase, bimodal, base_tmax, temp_amp, enso_sign)
    climatology: dict[str, tuple[float, float, bool, float, float, float]] = {
        "kenya_rift_valley": (3.4, 105.0, True, 25.0, 2.8, -0.5),
        "sa_highveld": (2.3, 15.0, False, 24.5, 6.2, -1.0),
        "west_africa_belt": (4.8, 175.0, True, 30.5, 3.0, -0.8),
        "brazil_cerrado": (4.2, 20.0, False, 29.0, 4.0, -0.9),
    }

    frames: list[pl.DataFrame] = []
    for region_id, region in REGIONS.items():
        base_p, rain_phase, bimodal, base_t, t_amp, enso_sign = climatology[region_id]
        angle = 2.0 * np.pi * (doy - rain_phase) / 365.25
        seasonal_rain = (
            0.55 + 0.35 * np.cos(2.0 * angle) + 0.15 * np.cos(angle)
            if bimodal
            else 0.55 + 0.45 * np.cos(angle)
        )
        # Regional drought episodes (e.g., 2018 SA drought, 2021 Cerrado drought)
        regional_drought = np.zeros(n_days, dtype=np.float64)
        if region_id == "sa_highveld":
            regional_drought[(years == 2018) & (months <= 6)] = -1.3
        elif region_id == "brazil_cerrado":
            regional_drought[(years == 2021) & (months >= 4) & (months <= 10)] = -1.5
        elif region_id == "kenya_rift_valley":
            regional_drought[(years == 2022) & (months >= 2) & (months <= 9)] = -1.4
        elif region_id == "west_africa_belt":
            regional_drought[(years == 2023) & (months >= 9)] = -1.3

        rain_mod = np.exp(0.28 * (enso_sign * enso_shock + regional_drought))
        mean_precip = np.maximum(base_p * np.maximum(seasonal_rain, 0.12) * rain_mod, 0.05)
        precip_mm = np.round(rng.gamma(shape=1.4, scale=mean_precip / 1.4, size=n_days), 3)

        temp_angle = 2.0 * np.pi * (doy - (15.0 if region.latitude < 0 else 195.0)) / 365.25
        heat_shock = -0.8 * (enso_sign * enso_shock + regional_drought)
        tmax_c = np.round(
            base_t + t_amp * np.cos(temp_angle) + heat_shock + rng.normal(0.0, 1.4, size=n_days),
            2,
        )
        solar_mj = np.round(
            np.clip(
                18.5
                + 3.5 * np.cos(temp_angle)
                - 0.25 * np.log1p(precip_mm)
                + rng.normal(0.0, 1.2, size=n_days),
                4.0,
                32.0,
            ),
            2,
        )

        # Causal AR(1) soil moisture driven by precipitation minus evaporative heat demand
        soil = np.empty(n_days, dtype=np.float64)
        sm = 0.55
        for i in range(n_days):
            inflow = 0.022 * np.log1p(float(precip_mm[i]))
            evap = 0.0018 * max(float(tmax_c[i]) - 15.0, 0.0)
            sm = float(np.clip(0.94 * sm + 0.06 * 0.50 + inflow - evap, 0.08, 0.95))
            soil[i] = sm

        # Causal lagged vegetation NDVI following soil moisture with seasonal vigor
        ndvi = np.empty(n_days, dtype=np.float64)
        nv = 0.52
        for i in range(n_days):
            target_nv = 0.18 + 0.68 * soil[i] - 0.008 * max(float(tmax_c[i]) - 32.0, 0.0)
            nv = float(
                np.clip(0.96 * nv + 0.04 * target_nv + rng.normal(0.0, 0.006), 0.10, 0.92)
            )
            ndvi[i] = nv

        frames.append(
            pl.DataFrame(
                {
                    "region_id": pl.repeat(region_id, n_days, eager=True),
                    "date": all_dates,
                    "latitude": np.full(n_days, region.latitude, dtype=np.float64),
                    "longitude": np.full(n_days, region.longitude, dtype=np.float64),
                    "precip_mm": precip_mm,
                    "tmax_c": tmax_c,
                    "solar_mj": solar_mj,
                    "soil_moisture": np.round(soil, 4),
                    "ndvi": np.round(ndvi, 4),
                    "event_time": ev_series,
                    "available_time": avail_series,
                }
            )
        )

    return (
        pl.concat(frames, how="vertical")
        .select(list(CLIMATE_COLUMNS))
        .sort(["region_id", "date"])
    )


def _normalize_climate_timestamps(df: pl.DataFrame) -> pl.DataFrame:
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
    return df.with_columns(exprs) if exprs else df


def build_geospatial_alpha_signals(
    climate_df: pl.DataFrame,
    *,
    as_of_date: date | datetime | str | None = None,
    regions: dict[str, RegionSpec] | None = None,
    permaticker_map: dict[str, int] | None = None,
    model_id: str = "cupel_geo_v1",
) -> pl.DataFrame:
    """Compute causal SPI-30/90, heatwave z-score, soil/NDVI anomalies & Track B ETF alpha signals.

    Strict PIT guarantee:
      - Filters `available_time <= decision_timestamp_utc(as_of_date)` before any calculation.
      - Uses strictly backward-looking rolling windows ordered by `available_time`, emitting each
        signal on its visibility date (`available_time.date()`), so corrupting future climate
        observations leaves all signals on or before `t` bit-identical.
    """
    region_registry = regions if regions is not None else REGIONS
    perm_map = permaticker_map if permaticker_map is not None else TRACK_B_PERMATICKERS

    empty_schema: dict[str, pl.DataType] = {
        "date": pl.Date,
        "permaticker": pl.Int64,
        "ticker": pl.String,
        "score": pl.Float64,
        "expected_return": pl.Float64,
        "vol_20d": pl.Float64,
        "sector": pl.String,
        "model_id": pl.String,
        "spi_30": pl.Float64,
        "spi_90": pl.Float64,
        "heatwave_z": pl.Float64,
        "soil_moisture_z": pl.Float64,
        "ndvi_anomaly": pl.Float64,
        "climate_stress_index": pl.Float64,
        "available_time": pl.Datetime("us", "UTC"),
    }
    if climate_df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    df = _normalize_climate_timestamps(climate_df)
    if as_of_date is not None:
        cutoff_ts = decision_timestamp_utc(as_of_date)
        df = df.filter(pl.col("available_time") <= cutoff_ts)
    if df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    # Sort strictly by (region_id, available_time, date) and compute purely causal anomalies
    df = df.sort(["region_id", "available_time", "date"])
    if "ndvi" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("ndvi"))

    base_feats = df.with_columns(
        [
            pl.col("precip_mm")
            .fill_null(0.0)
            .rolling_sum(window_size=30, min_samples=1)
            .over("region_id")
            .log1p()
            .alias("_log_p30"),
            pl.col("precip_mm")
            .fill_null(0.0)
            .rolling_sum(window_size=90, min_samples=1)
            .over("region_id")
            .log1p()
            .alias("_log_p90"),
            pl.col("tmax_c")
            .rolling_mean(window_size=7, min_samples=1)
            .over("region_id")
            .alias("_tmax_7d"),
            pl.col("soil_moisture")
            .rolling_mean(window_size=14, min_samples=1)
            .over("region_id")
            .alias("_sm_14d"),
            pl.col("ndvi")
            .rolling_mean(window_size=14, min_samples=1)
            .over("region_id")
            .alias("_ndvi_14d"),
        ]
    )

    def _causal_z(col_name: str, alias: str, baseline_window: int = 365) -> pl.Expr:
        mean_e = pl.col(col_name).rolling_mean(window_size=baseline_window, min_samples=15).over(
            "region_id"
        )
        std_e = pl.col(col_name).rolling_std(window_size=baseline_window, min_samples=15).over(
            "region_id"
        )
        return (
            pl.when(std_e.is_not_null() & (std_e > 1e-8))
            .then(((pl.col(col_name) - mean_e) / std_e).clip(-4.0, 4.0))
            .otherwise(0.0)
            .alias(alias)
        )

    anomalies = base_feats.with_columns(
        [
            _causal_z("_log_p30", "spi_30"),
            _causal_z("_log_p90", "spi_90"),
            _causal_z("_tmax_7d", "heatwave_z"),
            _causal_z("_sm_14d", "soil_moisture_z"),
            _causal_z("_ndvi_14d", "ndvi_anomaly"),
            pl.col("available_time")
            .map_elements(
                lambda ts: _next_session_date(ts),
                return_dtype=pl.Date,
            )
            .alias("signal_date"),
        ]
    ).with_columns(
        (
            -0.35 * pl.col("spi_30")
            - 0.25 * pl.col("spi_90")
            + 0.25 * pl.col("heatwave_z")
            - 0.15 * (0.5 * pl.col("soil_moisture_z") + 0.5 * pl.col("ndvi_anomaly"))
        )
        .clip(-3.5, 3.5)
        .alias("climate_stress_index")
    )

    # Build region -> ticker mapping table
    map_rows: list[dict[str, Any]] = []
    for region_id, spec in region_registry.items():
        for ticker in spec.tickers:
            map_rows.append(
                {
                    "region_id": region_id,
                    "ticker": ticker,
                    "direction": float(spec.stress_direction.get(ticker, 1.0)),
                    "permaticker": int(perm_map.get(ticker, 299999)),
                    "sector": TRACK_B_SECTORS.get(ticker, "Materials"),
                }
            )
    if not map_rows:
        return pl.DataFrame(schema=empty_schema)

    mapping_df = pl.DataFrame(map_rows).with_columns(pl.col("permaticker").cast(pl.Int64))

    joined = anomalies.join(mapping_df, on="region_id", how="inner")
    if joined.is_empty():
        return pl.DataFrame(schema=empty_schema)

    ticker_signals = (
        joined.with_columns(
            (pl.col("climate_stress_index") * pl.col("direction")).alias("_dir_signal")
        )
        .group_by(["signal_date", "permaticker", "ticker", "sector"])
        .agg(
            [
                pl.col("_dir_signal").mean().alias("score"),
                pl.col("spi_30").mean().alias("spi_30"),
                pl.col("spi_90").mean().alias("spi_90"),
                pl.col("heatwave_z").mean().alias("heatwave_z"),
                pl.col("soil_moisture_z").mean().alias("soil_moisture_z"),
                pl.col("ndvi_anomaly").mean().alias("ndvi_anomaly"),
                pl.col("climate_stress_index").mean().alias("climate_stress_index"),
                pl.col("available_time").max().alias("available_time"),
            ]
        )
        .rename({"signal_date": "date"})
        .with_columns(
            [
                (pl.col("score") * 0.004).alias("expected_return"),
                pl.lit(0.18).alias("vol_20d"),
                pl.lit(model_id).alias("model_id"),
            ]
        )
        .select(list(empty_schema.keys()))
        .sort(["date", "permaticker"])
    )

    if as_of_date is not None:
        ticker_signals = ticker_signals.filter(pl.col("date") <= to_date(as_of_date))
    return ticker_signals


def to_alpha_predictions(signals_df: pl.DataFrame) -> list[AlphaPrediction]:
    """Convert a geospatial signal DataFrame into validated `AlphaPrediction` Pydantic models."""
    required = (
        "date",
        "permaticker",
        "ticker",
        "score",
        "expected_return",
        "vol_20d",
        "sector",
        "model_id",
    )
    return [
        AlphaPrediction(**row)
        for row in signals_df.select(list(required)).iter_rows(named=True)
    ]

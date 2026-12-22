"""Cross-sectional equity, PIT fundamental, and ALFRED macro feature engineering (Phase 1).

Design invariants:
  1. Strict zero look-ahead: features at date `t` depend ONLY on observations with `date <= t`.
  2. Per-date cross-sectional Gauss-Rank scaling clipped to +/-3 sigma with sector neutralization.
  3. Continuous target: sector-neutralized, vol-scaled forward excess return over `[t+1, t+1+H]`
     (explicitly no Triple-Barrier Labeling and no Fractional Differentiation).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.special import ndtri

TRADING_DAYS_PER_YEAR = 252.0
SQRT_252 = math.sqrt(TRADING_DAYS_PER_YEAR)

EQUITY_FEATURE_COLUMNS: tuple[str, ...] = (
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "mom_126d",
    "mom_252d",
    "vol_20d_cs",
    "vol_60d_cs",
    "amihud_20d",
    "vol_shock_20d",
    "earnings_yield",
    "fcf_yield",
    "roe",
    "debt_to_equity",
    "ebitda_margin",
    "revenue_growth",
)


def get_feature_columns(df: pl.DataFrame) -> list[str]:
    """Return ordered list of engineered model feature columns present in `df`."""
    equity_cols = [c for c in EQUITY_FEATURE_COLUMNS if c in df.columns]
    macro_cols = sorted(
        c
        for c in df.columns
        if c.startswith("macro_") and (c.endswith("_z") or c.endswith("_chg_21d"))
    )
    return equity_cols + macro_cols


def _safe_div(num: pl.Expr, den: pl.Expr, *, positive_den_only: bool = True) -> pl.Expr:
    cond = den.is_not_null() & den.is_finite() & (den > 0.0 if positive_den_only else den != 0.0)
    return (
        pl.when(cond & num.is_not_null() & num.is_finite())
        .then(num / den)
        .otherwise(None)
        .cast(pl.Float64)
    )


def _gauss_rank_and_neutralize(
    df: pl.DataFrame,
    cols: list[str],
    *,
    clip_sigma: float = 3.0,
) -> pl.DataFrame:
    """Apply per-date cross-sectional Gauss-Rank (clipped to +/-clip_sigma) and sector demean."""
    if df.is_empty() or not cols:
        return df

    # Step 1: Compute per-date uniform quantiles u = rank / (n + 1) strictly within each date
    u_exprs: list[pl.Expr] = []
    for c in cols:
        clean = pl.col(c).cast(pl.Float64).fill_nan(None)
        r = clean.rank(method="average").over("date")
        n = clean.count().over("date")
        u_exprs.append(
            pl.when(clean.is_not_null() & (n > 0))
            .then(r / (n.cast(pl.Float64) + 1.0))
            .otherwise(None)
            .alias(f"__u_{c}")
        )

    work = df.with_columns(u_exprs)

    # Step 2: Inverse normal CDF (ndtri) vectorized in NumPy, clipped to +/-clip_sigma
    g_series: list[pl.Series] = []
    for c in cols:
        u_arr = work[f"__u_{c}"].to_numpy().astype(np.float64, copy=False)
        g_arr = np.full(u_arr.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(u_arr)
        if np.any(valid):
            u_clipped = np.clip(u_arr[valid], 1e-6, 1.0 - 1e-6)
            g_arr[valid] = np.clip(ndtri(u_clipped), -clip_sigma, clip_sigma)
        g_series.append(pl.Series(name=c, values=g_arr, dtype=pl.Float64).fill_nan(None))

    work = work.drop([f"__u_{c}" for c in cols]).with_columns(g_series)

    # Step 3: Sector neutralization per (date, sector), falling back to date mean for singletons
    neut_exprs: list[pl.Expr] = []
    for c in cols:
        col_e = pl.col(c)
        sec_cnt = col_e.count().over(["date", "sector"])
        sec_mean = col_e.mean().over(["date", "sector"])
        date_mean = col_e.mean().over("date")
        demeaned = (
            pl.when(col_e.is_not_null())
            .then(pl.when(sec_cnt >= 2).then(col_e - sec_mean).otherwise(col_e - date_mean))
            .otherwise(None)
            .clip(-clip_sigma, clip_sigma)
            .alias(c)
        )
        neut_exprs.append(demeaned)

    return work.with_columns(neut_exprs)


def _build_macro_regime_features(
    panel: pl.DataFrame,
    *,
    clip_sigma: float = 3.0,
) -> pl.DataFrame | None:
    """Compute strictly backward-looking time-series standardized ALFRED macro regime features."""
    raw_macro_cols = sorted(
        c
        for c in panel.columns
        if c.startswith("macro_") and not (c.endswith("_z") or c.endswith("_chg_21d"))
    )
    if not raw_macro_cols:
        return None

    macro_daily = (
        panel.select(["date", *raw_macro_cols])
        .group_by("date")
        .first()
        .sort("date")
    )

    exprs: list[pl.Expr] = []
    out_cols: list[str] = ["date"]
    for col in raw_macro_cols:
        x = pl.col(col).cast(pl.Float64).fill_nan(None)
        rmean = x.rolling_mean(window_size=252, min_samples=20)
        rstd = x.rolling_std(window_size=252, min_samples=20)
        z_name = f"{col}_z"
        chg_name = f"{col}_chg_21d"

        exprs.append(
            pl.when(x.is_not_null() & rmean.is_not_null() & rstd.is_not_null() & (rstd > 1e-10))
            .then(((x - rmean) / rstd).clip(-clip_sigma, clip_sigma))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias(z_name)
        )
        exprs.append(
            pl.when(
                x.is_not_null()
                & x.shift(21).is_not_null()
                & rstd.is_not_null()
                & (rstd > 1e-10)
            )
            .then(((x - x.shift(21)) / rstd).clip(-clip_sigma, clip_sigma))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias(chg_name)
        )
        out_cols.extend([z_name, chg_name])

    return macro_daily.with_columns(exprs).select(out_cols)


def build_cross_sectional_features(
    panel: pl.DataFrame,
    *,
    forward_horizon: int = 5,
    clip_sigma: float = 3.0,
) -> pl.DataFrame:
    """Build strictly PIT cross-sectional features and continuous forward excess return targets.

    Parameters
    ----------
    panel:
        Daily equity panel from `PITStore.build_pit_panel(...)`. Must contain at least
        `date`, `permaticker`, `ticker`, `closeadj` (or `close`), and `volume`.
    forward_horizon:
        Holding horizon `H` in trading days for the supervised return target spanning
        `[t+1, t+1+H]`. Must be >= 1.
    clip_sigma:
        Symmetric Gaussian rank clipping bound (default 3.0 sigma).

    Returns
    -------
    pl.DataFrame
        Sorted by `["date", "permaticker"]`, containing metadata (`date`, `permaticker`,
        `ticker`, `sector`, `closeadj`, `volume`, raw annualized `vol_20d`), Gauss-Ranked &
        sector-neutralized equity features, backward-looking ALFRED macro regime features,
        raw forward return (`fwd_ret`), and continuous sector-neutralized volatility-scaled
        target (`target`).
    """
    if forward_horizon < 1:
        raise ValueError(f"forward_horizon must be >= 1, got {forward_horizon}")

    if panel.is_empty():
        return panel.clone()

    price_col = "closeadj" if "closeadj" in panel.columns else "close"
    work = panel.sort(["permaticker", "date"])

    # Ensure required metadata & optional fundamental columns exist cleanly
    fill_missing: list[pl.Expr] = []
    if "closeadj" not in work.columns:
        fill_missing.append(pl.col(price_col).cast(pl.Float64).alias("closeadj"))
    if "sector" not in work.columns:
        fill_missing.append(pl.lit("Unknown").alias("sector"))
    for fcol in ("revenue", "netinc", "ebitda", "equity", "debt", "fcf", "shareswa"):
        if fcol not in work.columns:
            fill_missing.append(pl.lit(None, dtype=pl.Float64).alias(fcol))
    if fill_missing:
        work = work.with_columns(fill_missing)

    px = pl.col("closeadj").cast(pl.Float64)
    vol = pl.col("volume").cast(pl.Float64)

    # 1. Backward-only daily return, dollar volume, and volume shock primitives (strictly <= t)
    work = work.with_columns(
        [
            _safe_div(px - px.shift(1).over("permaticker"), px.shift(1).over("permaticker")).alias(
                "__ret_1d"
            ),
            (px * vol).alias("__dollar_vol"),
        ]
    )

    ret_1d = pl.col("__ret_1d")
    dvol = pl.col("__dollar_vol")

    # 2. Equity price/volume & PIT fundamental features (strictly <= t)
    mcap = pl.when(
        (px > 0.0) & pl.col("shareswa").is_not_null() & (pl.col("shareswa") > 0.0)
    ).then(px * pl.col("shareswa").cast(pl.Float64))

    rev = pl.col("revenue").cast(pl.Float64)
    rev_252 = rev.shift(252).over("permaticker")
    rev_63 = rev.shift(63).over("permaticker")
    rev_growth_yoy = _safe_div(rev - rev_252, rev_252, positive_den_only=True)
    rev_growth_qoq = _safe_div(rev - rev_63, rev_63, positive_den_only=True)

    amihud_daily = _safe_div(ret_1d.abs() * 1e6, dvol, positive_den_only=True)
    vol_mean_20 = vol.rolling_mean(window_size=20, min_samples=5).over("permaticker")

    work = work.with_columns(
        [
            # Momentum: 5d, and 21d/63d/126d/252d skipping recent 5d
            _safe_div(px, px.shift(5).over("permaticker")).sub(1.0).alias("mom_5d"),
            _safe_div(
                px.shift(5).over("permaticker"),
                px.shift(21).over("permaticker"),
            )
            .sub(1.0)
            .alias("mom_21d"),
            _safe_div(
                px.shift(5).over("permaticker"),
                px.shift(63).over("permaticker"),
            )
            .sub(1.0)
            .alias("mom_63d"),
            _safe_div(
                px.shift(5).over("permaticker"),
                px.shift(126).over("permaticker"),
            )
            .sub(1.0)
            .alias("mom_126d"),
            _safe_div(
                px.shift(5).over("permaticker"),
                px.shift(252).over("permaticker"),
            )
            .sub(1.0)
            .alias("mom_252d"),
            # Realized volatility (annualized, strictly <= t)
            (ret_1d.rolling_std(window_size=20, min_samples=10).over("permaticker") * SQRT_252)
            .alias("vol_20d"),
            (ret_1d.rolling_std(window_size=60, min_samples=20).over("permaticker") * SQRT_252)
            .alias("vol_60d"),
            # Liquidity & volume shock
            amihud_daily.rolling_mean(window_size=20, min_samples=5)
            .over("permaticker")
            .alias("amihud_20d"),
            pl.when(vol.is_not_null() & vol_mean_20.is_not_null() & (vol_mean_20 > 0.0))
            .then(((vol + 1.0) / (vol_mean_20 + 1.0)).log())
            .otherwise(None)
            .alias("vol_shock_20d"),
            # PIT fundamental ratios (fundamentals already joined strictly PIT with datekey < t)
            _safe_div(pl.col("netinc").cast(pl.Float64), mcap).alias("earnings_yield"),
            _safe_div(pl.col("fcf").cast(pl.Float64), mcap).alias("fcf_yield"),
            _safe_div(pl.col("netinc").cast(pl.Float64), pl.col("equity").cast(pl.Float64)).alias(
                "roe"
            ),
            _safe_div(pl.col("debt").cast(pl.Float64), pl.col("equity").cast(pl.Float64)).alias(
                "debt_to_equity"
            ),
            _safe_div(pl.col("ebitda").cast(pl.Float64), rev).alias("ebitda_margin"),
            pl.coalesce([rev_growth_yoy, rev_growth_qoq]).alias("revenue_growth"),
        ]
    )

    # Preserve raw annualized vol_20d for downstream AlphaPrediction & target vol-scaling;
    # duplicate into cross-sectional feature columns vol_20d_cs and vol_60d_cs.
    work = work.with_columns(
        [
            pl.col("vol_20d").alias("vol_20d_cs"),
            pl.col("vol_60d").alias("vol_60d_cs"),
        ]
    )

    # 3. Target: continuous sector-neutralized, vol-scaled forward excess return [t+1, t+1+H]
    px_t1 = px.shift(-1).over("permaticker")
    px_t1h = px.shift(-(1 + forward_horizon)).over("permaticker")
    work = work.with_columns(
        _safe_div(px_t1h - px_t1, px_t1, positive_den_only=True).alias("fwd_ret")
    )

    horizon_scale = math.sqrt(float(forward_horizon)) / SQRT_252
    fwd_sec_cnt = pl.col("fwd_ret").count().over(["date", "sector"])
    fwd_sec_mean = pl.col("fwd_ret").mean().over(["date", "sector"])
    fwd_date_mean = pl.col("fwd_ret").mean().over("date")
    horizon_vol = (
        pl.when(pl.col("vol_20d").is_not_null() & (pl.col("vol_20d") > 0.0))
        .then((pl.col("vol_20d") * horizon_scale).clip(0.01, None))
        .otherwise(0.02 * math.sqrt(float(forward_horizon)))
    )

    work = work.with_columns(
        pl.when(pl.col("fwd_ret").is_not_null())
        .then(
            (
                pl.when(fwd_sec_cnt >= 2)
                .then(pl.col("fwd_ret") - fwd_sec_mean)
                .otherwise(pl.col("fwd_ret") - fwd_date_mean)
            )
            / horizon_vol
        )
        .otherwise(None)
        .clip(-5.0, 5.0)
        .cast(pl.Float64)
        .alias("target")
    )

    # 4. Cross-sectional Gauss-Rank (+/-clip_sigma) and sector neutralization on equity features
    work = _gauss_rank_and_neutralize(
        work,
        list(EQUITY_FEATURE_COLUMNS),
        clip_sigma=clip_sigma,
    )

    # 5. Strictly backward-looking ALFRED macro regime features
    macro_feats = _build_macro_regime_features(panel, clip_sigma=clip_sigma)
    if macro_feats is not None:
        work = work.join(macro_feats, on="date", how="left")

    # 6. Clean output columns & deterministic ordering
    macro_out = sorted(
        c
        for c in work.columns
        if c.startswith("macro_") and (c.endswith("_z") or c.endswith("_chg_21d"))
    )
    keep_cols = [
        "date",
        "permaticker",
        "ticker",
        "sector",
        "closeadj",
        "volume",
        "vol_20d",
        *EQUITY_FEATURE_COLUMNS,
        *macro_out,
        "fwd_ret",
        "target",
    ]
    return work.select(keep_cols).sort(["date", "permaticker"])

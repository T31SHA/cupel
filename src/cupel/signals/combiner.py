"""Orthogonal Signal Blending & Automated Hard Gate 3 Evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from cupel.schemas import GateCheckResult


def _zscore_cross_section(df: pl.DataFrame, col: str, out_col: str) -> pl.DataFrame:
    """Cross-sectionally z-score `col` per date when multiple non-null tickers exist."""
    cnt = pl.col(col).count().over("date")
    mean = pl.col(col).mean().over("date")
    std = pl.col(col).std(ddof=0).over("date")
    expr = (
        pl.when(pl.col(col).is_null())
        .then(None)
        .when((cnt >= 2) & std.is_not_null() & (std > 1e-10))
        .then(((pl.col(col) - mean) / std).clip(-4.0, 4.0))
        .otherwise(pl.col(col).clip(-4.0, 4.0))
        .alias(out_col)
    )
    return df.with_columns(expr)


def _orthogonalize_against_base(
    df: pl.DataFrame,
    aux_col: str,
    base_col: str,
    out_col: str,
) -> pl.DataFrame:
    """Cross-sectionally residualize `aux_col` on `base_col` per date via OLS projection."""
    # Per-date beta = cov(aux, base) / var(base) computed strictly over rows where both are non-null
    valid = pl.col(aux_col).is_not_null() & pl.col(base_col).is_not_null()
    n_valid = valid.cast(pl.Int64).sum().over("date")
    aux_m = pl.when(valid).then(pl.col(aux_col)).otherwise(None).mean().over("date")
    base_m = pl.when(valid).then(pl.col(base_col)).otherwise(None).mean().over("date")

    cov_num = (
        pl.when(valid)
        .then((pl.col(aux_col) - aux_m) * (pl.col(base_col) - base_m))
        .otherwise(0.0)
        .sum()
        .over("date")
    )
    var_den = (
        pl.when(valid)
        .then((pl.col(base_col) - base_m) * (pl.col(base_col) - base_m))
        .otherwise(0.0)
        .sum()
        .over("date")
    )
    beta = pl.when((n_valid >= 3) & (var_den > 1e-10)).then(cov_num / var_den).otherwise(0.0)
    resid = (
        pl.when(pl.col(aux_col).is_null())
        .then(None)
        .otherwise((pl.col(aux_col) - beta * pl.col(base_col)).clip(-4.0, 4.0))
        .alias(out_col)
    )
    return df.with_columns(resid)


def _extract_aux_scores(aux_df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    score_col = "score" if "score" in aux_df.columns else target_col
    if score_col not in aux_df.columns:
        raise ValueError(f"Auxiliary signal DataFrame must contain 'score' or '{target_col}'.")
    join_cols = ["date", "ticker"]
    for c in join_cols:
        if c not in aux_df.columns:
            raise ValueError(f"Auxiliary signal DataFrame missing required join column '{c}'.")
    return (
        aux_df.select(["date", "ticker", pl.col(score_col).cast(pl.Float64).alias(target_col)])
        .with_columns(pl.col("date").cast(pl.Date))
        .group_by(["date", "ticker"])
        .agg(pl.col(target_col).mean())
    )


def blend_orthogonal_signals(
    base_scores: pl.DataFrame,
    *,
    nlp_scores: pl.DataFrame | None = None,
    geo_scores: pl.DataFrame | None = None,
    vol_throttle: pl.DataFrame | float | None = None,
    weights: tuple[float, float, float] = (0.65, 0.15, 0.20),
) -> pl.DataFrame:
    """Orthogonally blend base, NLP, and geospatial signals with volatility regime throttling.

    Steps:
      1. Cross-sectionally standardize each signal per date.
      2. Orthogonalize NLP and geospatial signals against `base_score` per date via OLS residuals
         so auxiliary signals contribute genuinely independent alpha.
      3. Renormalize active weights per row when an auxiliary signal is unavailable for a ticker,
         preventing missing Track B / 8-K coverage from diluting base alpha toward zero.
      4. Record `exposure_throttle` for the allocator to scale gross exposure after ranking.
         The throttle is not multiplied into scores, so a date-level scalar cannot freeze ranks.
    """
    if len(weights) != 3:
        raise ValueError(f"Expected 3 weights (base, nlp, geo); got {weights!r}")
    w_base, w_nlp, w_geo = (float(weights[0]), float(weights[1]), float(weights[2]))
    if w_base < 0.0 or w_nlp < 0.0 or w_geo < 0.0 or (w_base + w_nlp + w_geo) <= 0.0:
        raise ValueError(f"Weights must be non-negative with positive sum; got {weights!r}")

    if "date" not in base_scores.columns or "ticker" not in base_scores.columns:
        raise ValueError("base_scores must contain 'date' and 'ticker' columns.")
    base_col = "score" if "score" in base_scores.columns else "base_score"
    if base_col not in base_scores.columns:
        raise ValueError("base_scores must contain 'score' or 'base_score' column.")

    df = base_scores.with_columns(
        [
            pl.col("date").cast(pl.Date),
            pl.col(base_col).cast(pl.Float64).alias("_base_raw"),
        ]
    )

    if nlp_scores is not None and not nlp_scores.is_empty():
        nlp_clean = _extract_aux_scores(nlp_scores, "_nlp_raw")
        df = df.join(nlp_clean, on=["date", "ticker"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_nlp_raw"))

    if geo_scores is not None and not geo_scores.is_empty():
        geo_clean = _extract_aux_scores(geo_scores, "_geo_raw")
        df = df.join(geo_clean, on=["date", "ticker"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_geo_raw"))

    if df.is_empty():
        return df.drop(["_base_raw", "_nlp_raw", "_geo_raw"]).with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("base_score_z"),
                pl.lit(None, dtype=pl.Float64).alias("nlp_score_orth"),
                pl.lit(None, dtype=pl.Float64).alias("geo_score_orth"),
                pl.lit(None, dtype=pl.Float64).alias("exposure_throttle"),
                pl.lit(None, dtype=pl.Float64).alias("blended_score"),
            ]
        )

    df = _zscore_cross_section(df, "_base_raw", "base_score_z")
    df = _zscore_cross_section(df, "_nlp_raw", "_nlp_z")
    df = _zscore_cross_section(df, "_geo_raw", "_geo_z")

    df = _orthogonalize_against_base(df, "_nlp_z", "base_score_z", "nlp_score_orth")
    df = _orthogonalize_against_base(df, "_geo_z", "base_score_z", "geo_score_orth")

    # Apply volatility exposure throttle
    if vol_throttle is None:
        df = df.with_columns(pl.lit(1.0).alias("exposure_throttle"))
    elif isinstance(vol_throttle, (int, float)):
        thr_val = float(vol_throttle)
        if not (0.0 < thr_val <= 1.0):
            raise ValueError(f"Scalar vol_throttle must be in (0, 1]; got {thr_val}")
        df = df.with_columns(pl.lit(thr_val).alias("exposure_throttle"))
    elif isinstance(vol_throttle, pl.DataFrame):
        if "date" not in vol_throttle.columns or "exposure_throttle" not in vol_throttle.columns:
            raise ValueError(
                "vol_throttle DataFrame must contain 'date' and 'exposure_throttle' columns."
            )
        thr_df = (
            vol_throttle.select(
                [
                    pl.col("date").cast(pl.Date),
                    pl.col("exposure_throttle").cast(pl.Float64).clip(0.0, 1.0),
                ]
            )
            .unique(subset=["date"], keep="last")
        )
        df = df.join(thr_df, on="date", how="left").with_columns(
            pl.col("exposure_throttle").fill_null(1.0)
        )
    else:
        raise TypeError(f"Unsupported vol_throttle type: {type(vol_throttle)!r}")

    # Row-wise active weight renormalization so missing aux signals never shrink base alpha
    act_base = pl.when(pl.col("base_score_z").is_not_null()).then(w_base).otherwise(0.0)
    act_nlp = pl.when(pl.col("nlp_score_orth").is_not_null()).then(w_nlp).otherwise(0.0)
    act_geo = pl.when(pl.col("geo_score_orth").is_not_null()).then(w_geo).otherwise(0.0)
    total_w = act_base + act_nlp + act_geo

    raw_blend = (
        act_base * pl.col("base_score_z").fill_null(0.0)
        + act_nlp * pl.col("nlp_score_orth").fill_null(0.0)
        + act_geo * pl.col("geo_score_orth").fill_null(0.0)
    )
    blended = (
        pl.when(total_w > 0.0)
        .then(raw_blend / total_w)
        .otherwise(0.0)
    )

    df = df.with_columns(
        [
            blended.alias("blended_score"),
            blended.alias("score"),
        ]
    ).drop(["_base_raw", "_nlp_raw", "_geo_raw", "_nlp_z", "_geo_z"])

    sort_cols = ["date", "permaticker"] if "permaticker" in df.columns else ["date", "ticker"]
    return df.sort(sort_cols)


# ---------------------------------------------------------------------------
# Hard Gate 3: Net Sharpe Lift OR Relative Max-Drawdown Reduction
# ---------------------------------------------------------------------------


def _as_return_array(values: Sequence[float] | np.ndarray | pl.Series) -> np.ndarray:
    if isinstance(values, pl.Series):
        arr = values.to_numpy().astype(np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D return series; got shape {arr.shape}")
    if len(arr) < 2:
        raise ValueError(f"Return series must contain at least 2 observations; got {len(arr)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Return series contains NaN or infinite values.")
    return arr


def _annualized_sharpe(rets: np.ndarray, periods_per_year: int) -> float:
    std = float(np.std(rets, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float((np.mean(rets) / std) * np.sqrt(float(periods_per_year)))


def _max_drawdown(rets: np.ndarray) -> float:
    equity = np.cumprod(1.0 + rets)
    running_peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    drawdowns = (equity / np.maximum(running_peak, 1e-12)) - 1.0
    return float(np.min(drawdowns))


def evaluate_hard_gate_3(
    base_returns: Sequence[float] | np.ndarray | pl.Series,
    enhanced_returns: Sequence[float] | np.ndarray | pl.Series,
    *,
    min_sharpe_lift: float = 0.15,
    min_maxdd_reduction_pct: float = 0.15,
    periods_per_year: int = 252,
) -> GateCheckResult:
    """Evaluate Hard Gate 3: enhanced signals must achieve Sharpe lift OR MaxDD reduction.

    Passes iff:
      - `enhanced_sharpe - base_sharpe >= min_sharpe_lift` (default `+0.15`), OR
      - `(|base_max_dd| - |enhanced_max_dd|) / |base_max_dd| >= min_maxdd_reduction_pct` (15%).
    """
    base_arr = _as_return_array(base_returns)
    enh_arr = _as_return_array(enhanced_returns)
    if len(base_arr) != len(enh_arr):
        raise ValueError(
            f"base_returns ({len(base_arr)}) and enhanced_returns ({len(enh_arr)}) "
            "must have equal length."
        )

    base_sharpe = _annualized_sharpe(base_arr, periods_per_year)
    enh_sharpe = _annualized_sharpe(enh_arr, periods_per_year)
    sharpe_lift = enh_sharpe - base_sharpe

    base_dd = _max_drawdown(base_arr)
    enh_dd = _max_drawdown(enh_arr)
    base_dd_mag = abs(base_dd)
    enh_dd_mag = abs(enh_dd)
    maxdd_reduction_pct = (
        (base_dd_mag - enh_dd_mag) / base_dd_mag if base_dd_mag > 1e-12 else 0.0
    )

    eps = 1e-12
    sharpe_pass = sharpe_lift >= (min_sharpe_lift - eps)
    dd_pass = maxdd_reduction_pct >= (min_maxdd_reduction_pct - eps)
    passed = sharpe_pass or dd_pass

    reasons: list[str] = []
    if sharpe_pass:
        reasons.append(f"Sharpe lift +{sharpe_lift:.3f} >= +{min_sharpe_lift:.2f}")
    if dd_pass:
        reasons.append(
            f"MaxDD reduction {maxdd_reduction_pct * 100:.1f}% >= "
            f"{min_maxdd_reduction_pct * 100:.1f}%"
        )
    if not passed:
        reasons.append(
            f"Sharpe lift {sharpe_lift:+.3f} (< +{min_sharpe_lift:.2f}) and "
            f"MaxDD reduction {maxdd_reduction_pct * 100:.1f}% "
            f"(< {min_maxdd_reduction_pct * 100:.1f}%)"
        )

    return GateCheckResult(
        gate_name="hard_gate_3",
        passed=passed,
        metrics={
            "base_sharpe": round(base_sharpe, 6),
            "enhanced_sharpe": round(enh_sharpe, 6),
            "sharpe_lift": round(sharpe_lift, 6),
            "base_max_drawdown": round(base_dd, 6),
            "enhanced_max_drawdown": round(enh_dd, 6),
            "maxdd_reduction_pct": round(maxdd_reduction_pct, 6),
        },
        thresholds={
            "min_sharpe_lift": float(min_sharpe_lift),
            "min_maxdd_reduction_pct": float(min_maxdd_reduction_pct),
        },
        details=("PASS: " if passed else "FAIL: ") + "; ".join(reasons),
    )

"""Anti-overfitting statistical validation: CPCV, CSCV/PBO, DSR (N_eff), and FF5+Mom HAC alpha."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from cupel.schemas import HEDGE_TICKER

EULER_MASCHERONI = 0.5772156649015329
TRADING_DAYS_PER_YEAR = 252.0


class CombinatorialPurgedCV:
    """Panel-aware Combinatorial Purged Cross-Validation (CPCV) with date-level purge & embargo.

    Splits the unique sorted trading dates into `n_splits` contiguous chronological blocks,
    iterates over all `C(n_splits, n_test_splits)` test combinations, and enforces:
      - Zero date overlap between train and test.
      - Purging: no training date within `purge_days` trading days strictly before any test block.
      - Embargo: no training date within `embargo_days` trading days strictly after any test block.
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        purge_days: int = 10,
        embargo_days: int = 10,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        if not (1 <= n_test_splits < n_splits):
            raise ValueError(
                f"n_test_splits ({n_test_splits}) must satisfy "
                f"1 <= n_test_splits < n_splits ({n_splits})"
            )
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days and embargo_days must be >= 0")

        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.purge_days = purge_days
        self.embargo_days = embargo_days

    def get_n_splits(self) -> int:
        """Return total number of combinatorial train/test splits `C(n_splits, n_test_splits)`."""
        return math.comb(self.n_splits, self.n_test_splits)

    def _split_date_indices(self, n_dates: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if n_dates < self.n_splits:
            raise ValueError(
                f"Need at least n_splits={self.n_splits} unique dates, got {n_dates}"
            )
        blocks = [arr for arr in np.array_split(np.arange(n_dates, dtype=np.int64), self.n_splits)]

        for test_combo in itertools.combinations(range(self.n_splits), self.n_test_splits):
            test_mask = np.zeros(n_dates, dtype=bool)
            for blk_idx in test_combo:
                test_mask[blocks[blk_idx]] = True

            # Identify contiguous test blocks and apply strict purge (before) & embargo (after)
            excluded = test_mask.copy()
            test_pos = np.flatnonzero(test_mask)
            if test_pos.size > 0:
                splits = np.where(np.diff(test_pos) > 1)[0] + 1
                contiguous_blocks = np.split(test_pos, splits)
                for cblk in contiguous_blocks:
                    b_start = int(cblk[0])
                    b_end = int(cblk[-1])
                    p_lo = max(0, b_start - self.purge_days)
                    excluded[p_lo:b_start] = True
                    e_hi = min(n_dates, b_end + self.embargo_days + 1)
                    excluded[b_end + 1 : e_hi] = True

            train_date_idx = np.flatnonzero(~excluded)
            test_date_idx = np.flatnonzero(test_mask)
            yield train_date_idx, test_date_idx

    def split_dates(
        self, unique_dates: Sequence[date] | np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield `(train_dates, test_dates)` arrays over sorted unique trading dates."""
        sorted_dates = np.array(sorted(set(unique_dates)), dtype=object)
        for tr_pos, te_pos in self._split_date_indices(len(sorted_dates)):
            yield sorted_dates[tr_pos], sorted_dates[te_pos]

    def split(
        self,
        data: pl.DataFrame | pd.DataFrame | Sequence[date] | np.ndarray,
        *,
        date_col: str = "date",
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield panel-level `(train_row_indices, test_row_indices)` for every CPCV combination."""
        if isinstance(data, pl.DataFrame):
            row_dates = data[date_col].to_numpy()
        elif isinstance(data, pd.DataFrame):
            row_dates = data[date_col].to_numpy()
        else:
            row_dates = np.asarray(data)

        if row_dates.ndim != 1 or row_dates.size == 0:
            raise ValueError("Input dates must be a non-empty 1D sequence or DataFrame.")

        unique_dates, inverse = np.unique(row_dates, return_inverse=True)
        for tr_date_idx, te_date_idx in self._split_date_indices(len(unique_dates)):
            tr_mask = np.isin(inverse, tr_date_idx)
            te_mask = np.isin(inverse, te_date_idx)
            yield np.flatnonzero(tr_mask), np.flatnonzero(te_mask)


def compute_pbo(
    trial_returns_matrix: np.ndarray,
    *,
    n_subsets: int = 12,
) -> float:
    """Compute Probability of Backtest Overfitting (PBO) via CSCV (Bailey et al. 2015).

    Parameters
    ----------
    trial_returns_matrix:
        2D array of shape `(T, N)` containing periodic returns for `N >= 2` strategy trials
        aligned over `T` time periods.
    n_subsets:
        Even number `S` of equal chronological subsets used to generate `C(S, S/2)` symmetric
        IS/OOS partitions (default 12 -> 924 partitions).

    Returns
    -------
    float
        Estimated PBO in `[0.0, 1.0]` — the probability that the in-sample optimal trial
        underperforms the out-of-sample median (`logit(omega) <= 0`).
    """
    mat = np.asarray(trial_returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"trial_returns_matrix must be 2D (T, N), got shape {mat.shape}")
    t_len, n_trials = mat.shape
    if n_trials < 2:
        return 0.0
    if t_len < 8:
        raise ValueError(f"Need at least 8 time periods to compute PBO, got {t_len}")

    # Replace any non-finite values with 0.0 for numerical robustness
    mat = np.where(np.isfinite(mat), mat, 0.0)

    # Ensure even number of subsets S >= 4 with at least 2 observations per subset
    s_eff = min(n_subsets, t_len // 2)
    s_eff = s_eff - (s_eff % 2)
    if s_eff < 4:
        s_eff = 4

    usable_t = (t_len // s_eff) * s_eff
    block_len = usable_t // s_eff
    blocks = mat[:usable_t].reshape(s_eff, block_len, n_trials)

    # Precompute sufficient statistics per block: sum and sum of squares -> shape (S, N)
    blk_sum = blocks.sum(axis=1)
    blk_sum2 = np.square(blocks).sum(axis=1)
    total_sum = blk_sum.sum(axis=0)
    total_sum2 = blk_sum2.sum(axis=0)

    half_s = s_eff // 2
    half_t = float(half_s * block_len)
    denom_dof = max(half_t - 1.0, 1.0)

    combos = list(itertools.combinations(range(s_eff), half_s))
    n_combos = len(combos)

    # Build binary selection matrix M of shape (n_combos, S)
    sel = np.zeros((n_combos, s_eff), dtype=np.float64)
    for row_i, comb in enumerate(combos):
        sel[row_i, list(comb)] = 1.0

    # Vectorized IS and OOS Sharpe ratios across all combinations: shape (n_combos, N)
    is_sum = sel @ blk_sum
    is_sum2 = sel @ blk_sum2
    oos_sum = total_sum[None, :] - is_sum
    oos_sum2 = total_sum2[None, :] - is_sum2

    is_mean = is_sum / half_t
    is_var = np.maximum((is_sum2 - half_t * np.square(is_mean)) / denom_dof, 0.0)
    is_std = np.sqrt(is_var)
    is_sr = np.where(is_std > 1e-12, is_mean / is_std, 0.0)

    oos_mean = oos_sum / half_t
    oos_var = np.maximum((oos_sum2 - half_t * np.square(oos_mean)) / denom_dof, 0.0)
    oos_std = np.sqrt(oos_var)
    oos_sr = np.where(oos_std > 1e-12, oos_mean / oos_std, 0.0)

    # For each combination, select IS winner and compute its OOS relative rank omega in (0, 1)
    best_is_idx = np.argmax(is_sr, axis=1)
    winner_oos_sr = oos_sr[np.arange(n_combos), best_is_idx]

    # Count strictly less + half ties -> average rank in [1, N], normalized by (N + 1)
    less_cnt = np.sum(oos_sr < winner_oos_sr[:, None], axis=1)
    eq_cnt = np.sum(oos_sr == winner_oos_sr[:, None], axis=1)
    avg_rank = less_cnt + 0.5 * (eq_cnt + 1.0)
    omega = np.clip(avg_rank / float(n_trials + 1), 1e-9, 1.0 - 1e-9)
    logits = np.log(omega / (1.0 - omega))

    pbo = float(np.mean(logits <= 0.0))
    return float(np.clip(pbo, 0.0, 1.0))


def compute_effective_trials(trial_returns_matrix: np.ndarray) -> float:
    """Compute effective number of independent trials `N_eff` via correlation eigenvalue structure.

    Uses the eigenvalue participation ratio of the `(N, N)` trial correlation matrix `R`:
        `N_eff = (sum_k lambda_k)^2 / sum_k (lambda_k^2) = N^2 / tr(R^2)`

    Properties:
      - `N_eff == N` iff all `N` trials are mutually uncorrelated (`R = I`).
      - `N_eff == 1.0` iff all trials are perfectly collinear (`|R_ij| = 1`).
      - Strictly `1.0 <= N_eff <= N` and `N_eff < N` whenever any non-zero correlation exists.
    """
    mat = np.asarray(trial_returns_matrix, dtype=np.float64)
    if mat.ndim == 1:
        return 1.0
    if mat.ndim != 2:
        raise ValueError(f"trial_returns_matrix must be 2D (T, N), got shape {mat.shape}")

    t_len, n_trials = mat.shape
    if n_trials <= 1 or t_len < 2:
        return 1.0

    mat = np.where(np.isfinite(mat), mat, 0.0)
    stds = np.std(mat, axis=0, ddof=1)
    valid_cols = stds > 1e-12

    if not np.any(valid_cols):
        return 1.0

    corr = np.eye(n_trials, dtype=np.float64)
    valid_idx = np.flatnonzero(valid_cols)
    if valid_idx.size >= 2:
        sub_corr = np.corrcoef(mat[:, valid_idx], rowvar=False)
        sub_corr = np.where(np.isfinite(sub_corr), sub_corr, 0.0)
        np.fill_diagonal(sub_corr, 1.0)
        corr[np.ix_(valid_idx, valid_idx)] = sub_corr

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.clip(eigvals, 0.0, None)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(np.square(eigvals)))
    if s2 <= 1e-12:
        return 1.0

    n_eff = (s1 * s1) / s2
    return float(np.clip(n_eff, 1.0, float(n_trials)))


def compute_deflated_sharpe(
    returns: np.ndarray | Sequence[float],
    n_eff_trials: float,
    *,
    sr_benchmark: float = 0.0,
    sr_std: float | None = None,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    Corrects the observed Sharpe ratio for:
      1. Multiple testing across `n_eff_trials` effective independent trials.
      2. Non-normality of returns via skewness (`gamma_3`) and Pearson kurtosis (`gamma_4`).

    Parameters
    ----------
    returns:
        1D periodic (daily) return stream.
    n_eff_trials:
        Effective number of independent trials (`>= 1.0`), e.g. from `compute_effective_trials`.
    sr_benchmark:
        Annualized baseline benchmark Sharpe ratio (default 0.0).
    sr_std:
        Optional cross-trial standard deviation of per-period Sharpe ratios. Defaults to the
        null sampling standard deviation `1 / sqrt(T - 1)`.
    annualization:
        Periods per year used to scale `sr_benchmark` to per-period units (default 252).

    Returns
    -------
    float
        Deflated Sharpe Ratio probability in `[0.0, 1.0]`.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = r.size
    if t_len < 3:
        return 0.0

    r_std = float(np.std(r, ddof=1))
    if r_std <= 1e-12:
        return 0.0

    sr_hat = float(np.mean(r)) / r_std
    n_eff = max(float(n_eff_trials), 1.0)

    # Expected maximum null Sharpe ratio across n_eff independent trials
    sigma_sr = float(sr_std) if sr_std is not None else 1.0 / math.sqrt(float(t_len - 1))
    base_sr = float(sr_benchmark) / math.sqrt(annualization)
    if n_eff <= 1.0 + 1e-9:
        sr_star = base_sr
    else:
        p1 = min(max(1.0 - 1.0 / n_eff, 1e-12), 1.0 - 1e-12)
        p2 = min(max(1.0 - 1.0 / (n_eff * math.e), 1e-12), 1.0 - 1e-12)
        e_max_z = (1.0 - EULER_MASCHERONI) * float(stats.norm.ppf(p1)) + EULER_MASCHERONI * float(
            stats.norm.ppf(p2)
        )
        sr_star = base_sr + sigma_sr * max(e_max_z, 0.0)

    # Non-normality adjustment: skewness (gamma_3) & Pearson kurtosis (gamma_4, normal=3.0)
    skew = float(stats.skew(r, bias=False)) if t_len >= 3 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False, bias=False)) if t_len >= 4 else 3.0
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(kurt):
        kurt = 3.0

    var_term = max(1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat * sr_hat), 1e-12)
    denom = math.sqrt(var_term / float(t_len - 1))
    z_score = (sr_hat - sr_star) / max(denom, 1e-12)
    return float(stats.norm.cdf(z_score))


def build_synthetic_ff5_mom_factors(
    panel: pl.DataFrame,
    *,
    spy_prices: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build strictly PIT daily proxy FF5 + Momentum factors from a PIT equity panel.

    Used when external Ken French CSV files are absent. Every factor sorts stocks using
    lagged (`t-1`) PIT characteristics and computes equal-weight top-30% minus bottom-30%
    returns on day `t`.
    """
    if panel.is_empty():
        return pl.DataFrame(
            schema={
                "date": pl.Date,
                "Mkt_RF": pl.Float64,
                "SMB": pl.Float64,
                "HML": pl.Float64,
                "RMW": pl.Float64,
                "CMA": pl.Float64,
                "MOM": pl.Float64,
                "RF": pl.Float64,
            }
        )

    px_col = "closeadj" if "closeadj" in panel.columns else "close"
    work = panel
    if "ticker" in work.columns:
        work = work.filter(pl.col("ticker") != HEDGE_TICKER)
    work = work.sort(["permaticker", "date"])

    # Fill optional columns if missing
    add_missing: list[pl.Expr] = []
    for col in ("shareswa", "equity", "ebitda", "revenue"):
        if col not in work.columns:
            add_missing.append(pl.lit(None, dtype=pl.Float64).alias(col))
    if add_missing:
        work = work.with_columns(add_missing)

    px = pl.col(px_col).cast(pl.Float64)
    mcap = px * pl.col("shareswa").cast(pl.Float64)
    rev = pl.col("revenue").cast(pl.Float64)
    rev_lag = rev.shift(252).over("permaticker")

    # Compute returns on day t and strictly lagged (t-1) factor sort characteristics
    work = work.with_columns(
        [
            (px / px.shift(1).over("permaticker") - 1.0).alias("__ret"),
            mcap.shift(1).over("permaticker").alias("__size"),
            (pl.col("equity").cast(pl.Float64) / mcap)
            .shift(1)
            .over("permaticker")
            .alias("__bm"),
            (pl.col("ebitda").cast(pl.Float64) / pl.col("equity").cast(pl.Float64))
            .shift(1)
            .over("permaticker")
            .alias("__prof"),
            ((rev - rev_lag) / rev_lag.abs())
            .shift(1)
            .over("permaticker")
            .alias("__inv"),
            (px.shift(21).over("permaticker") / px.shift(252).over("permaticker") - 1.0)
            .shift(1)
            .over("permaticker")
            .alias("__mom"),
        ]
    )

    def _long_short_factor(char_col: str, *, invert: bool = False, name: str) -> pl.DataFrame:
        sub = work.select(["date", "__ret", pl.col(char_col).fill_nan(None).alias("__c")]).filter(
            pl.col("__ret").is_not_null()
            & pl.col("__ret").is_finite()
            & pl.col("__c").is_not_null()
            & pl.col("__c").is_finite()
        )
        if sub.is_empty():
            return pl.DataFrame(schema={"date": pl.Date, name: pl.Float64})

        ranked = sub.with_columns(
            (
                pl.col("__c").rank(method="average").over("date")
                / (pl.col("__c").count().over("date").cast(pl.Float64) + 1.0)
            ).alias("__q")
        )
        agg = ranked.group_by("date").agg(
            [
                pl.col("__ret").filter(pl.col("__q") >= 0.70).mean().alias("__hi"),
                pl.col("__ret").filter(pl.col("__q") <= 0.30).mean().alias("__lo"),
            ]
        )
        expr = (
            (pl.col("__lo") - pl.col("__hi")) if invert else (pl.col("__hi") - pl.col("__lo"))
        )
        return agg.select(["date", expr.fill_null(0.0).cast(pl.Float64).alias(name)])

    # Risk-free rate from macro_dff if present, else 0.0
    dates_df = work.select("date").unique().sort("date")
    if "macro_dff" in panel.columns:
        rf_df = (
            panel.select(["date", "macro_dff"])
            .group_by("date")
            .first()
            .select(
                [
                    "date",
                    (
                        pl.col("macro_dff").cast(pl.Float64).fill_null(0.0).clip(0.0, None)
                        / (100.0 * TRADING_DAYS_PER_YEAR)
                    ).alias("RF"),
                ]
            )
        )
    else:
        rf_df = dates_df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("RF"))

    # Market return from SPY if provided, else equal-weight universe mean
    if spy_prices is not None and not spy_prices.is_empty():
        spx_col = "closeadj" if "closeadj" in spy_prices.columns else "close"
        spx_px = pl.col(spx_col).cast(pl.Float64)
        mkt_df = (
            spy_prices.sort("date")
            .unique(subset=["date"], keep="last")
            .select(
                [
                    "date",
                    (spx_px / spx_px.shift(1) - 1.0).fill_null(0.0).alias("__mkt"),
                ]
            )
        )
    else:
        mkt_df = (
            work.filter(pl.col("__ret").is_not_null() & pl.col("__ret").is_finite())
            .group_by("date")
            .agg(pl.col("__ret").mean().fill_null(0.0).alias("__mkt"))
        )

    smb = _long_short_factor("__size", invert=True, name="SMB")
    hml = _long_short_factor("__bm", invert=False, name="HML")
    rmw = _long_short_factor("__prof", invert=False, name="RMW")
    cma = _long_short_factor("__inv", invert=True, name="CMA")
    mom = _long_short_factor("__mom", invert=False, name="MOM")

    factors = (
        dates_df.join(mkt_df, on="date", how="left")
        .join(rf_df, on="date", how="left")
        .join(smb, on="date", how="left")
        .join(hml, on="date", how="left")
        .join(rmw, on="date", how="left")
        .join(cma, on="date", how="left")
        .join(mom, on="date", how="left")
        .with_columns(
            [
                pl.col("__mkt").fill_null(0.0),
                pl.col("RF").fill_null(0.0),
                pl.col("SMB").fill_null(0.0),
                pl.col("HML").fill_null(0.0),
                pl.col("RMW").fill_null(0.0),
                pl.col("CMA").fill_null(0.0),
                pl.col("MOM").fill_null(0.0),
            ]
        )
        .with_columns((pl.col("__mkt") - pl.col("RF")).alias("Mkt_RF"))
        .select(["date", "Mkt_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"])
        .sort("date")
    )
    return factors


def _align_strategy_and_factors(
    strategy_returns: pl.DataFrame | pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
    factor_returns: pl.DataFrame | pd.DataFrame | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Normalize and align strategy return vector and factor return matrix."""
    if isinstance(strategy_returns, pl.DataFrame) and isinstance(factor_returns, pl.DataFrame):
        ret_col = (
            "net_return"
            if "net_return" in strategy_returns.columns
            else "return"
            if "return" in strategy_returns.columns
            else [c for c in strategy_returns.columns if c != "date"][0]
        )
        joined = (
            strategy_returns.select(["date", pl.col(ret_col).cast(pl.Float64).alias("__y")])
            .join(factor_returns, on="date", how="inner")
            .sort("date")
        )
        factor_cols = [c for c in factor_returns.columns if c not in ("date", "RF")]
        y = joined["__y"].to_numpy().astype(np.float64, copy=False)
        if "RF" in joined.columns:
            y = y - joined["RF"].cast(pl.Float64).fill_null(0.0).to_numpy()
        x_f = joined.select([pl.col(c).cast(pl.Float64) for c in factor_cols]).to_numpy().astype(
            np.float64, copy=False
        )
        return y, x_f, factor_cols

    if isinstance(factor_returns, pd.DataFrame):
        factor_cols = [str(c) for c in factor_returns.columns if str(c) not in ("date", "RF")]
        x_f = factor_returns[factor_cols].to_numpy(dtype=np.float64)
        rf = (
            factor_returns["RF"].to_numpy(dtype=np.float64)
            if "RF" in factor_returns.columns
            else np.zeros(len(factor_returns), dtype=np.float64)
        )
        if isinstance(strategy_returns, (pd.Series, pd.DataFrame)):
            y_raw = strategy_returns.to_numpy(dtype=np.float64).reshape(-1)
        else:
            y_raw = np.asarray(strategy_returns, dtype=np.float64).reshape(-1)
        y = y_raw - rf
        return y, x_f, factor_cols

    if isinstance(factor_returns, pl.DataFrame):
        factor_cols = [c for c in factor_returns.columns if c not in ("date", "RF")]
        x_f = factor_returns.select([pl.col(c).cast(pl.Float64) for c in factor_cols]).to_numpy()
        y = np.asarray(strategy_returns, dtype=np.float64).reshape(-1)
        if "RF" in factor_returns.columns:
            y = y - factor_returns["RF"].cast(pl.Float64).fill_null(0.0).to_numpy()
        return y, x_f.astype(np.float64, copy=False), factor_cols

    # Raw NumPy array path
    x_f = np.asarray(factor_returns, dtype=np.float64)
    if x_f.ndim == 1:
        x_f = x_f[:, None]
    y = np.asarray(strategy_returns, dtype=np.float64).reshape(-1)
    factor_cols = [f"factor_{i}" for i in range(x_f.shape[1])]
    return y, x_f, factor_cols


def compute_ff5_mom_attribution(
    strategy_returns: pl.DataFrame | pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
    factor_returns: pl.DataFrame | pd.DataFrame | np.ndarray,
    *,
    nw_lags: int | None = None,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Compute OLS alpha, annualized alpha, and Newey-West HAC t-statistic vs FF5 + Momentum.

    Parameters
    ----------
    strategy_returns:
        Daily strategy returns (Polars DataFrame with `date` & `net_return`/`return`, pandas
        Series, or 1D NumPy array).
    factor_returns:
        Factor return matrix (`Mkt_RF`, `SMB`, `HML`, `RMW`, `CMA`, `MOM`, optional `RF`).
    nw_lags:
        Number of Bartlett-kernel lags for Newey-West HAC covariance. Defaults to the
        Newey-West (1994) automatic rule `floor(4 * (T / 100)^(2/9))`.
    annualization:
        Trading periods per year (default 252).
    """
    y, x_f, factor_cols = _align_strategy_and_factors(strategy_returns, factor_returns)
    if y.shape[0] != x_f.shape[0]:
        raise ValueError(
            f"Length mismatch: strategy_returns ({y.shape[0]}) vs factor_returns ({x_f.shape[0]})"
        )

    valid = np.isfinite(y) & np.all(np.isfinite(x_f), axis=1)
    y = y[valid]
    x_f = x_f[valid]
    t_len = y.shape[0]
    k = x_f.shape[1]
    p = k + 1

    if t_len <= p + 2:
        raise ValueError(f"Insufficient valid observations ({t_len}) for {k} factors.")

    x_design = np.column_stack([np.ones(t_len, dtype=np.float64), x_f])
    beta, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)
    resid = y - x_design @ beta

    # Newey-West (1987) HAC covariance with Bartlett kernel
    lags = (
        int(nw_lags)
        if nw_lags is not None
        else max(1, int(math.floor(4.0 * ((t_len / 100.0) ** (2.0 / 9.0)))))
    )
    lags = min(lags, t_len - 2)

    xe = x_design * resid[:, None]
    meat = xe.T @ xe
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / float(lags + 1)
        gamma = xe[lag:].T @ xe[:-lag]
        meat = meat + weight * (gamma + gamma.T)

    xtx_inv = np.linalg.pinv(x_design.T @ x_design)
    dof_scale = float(t_len) / float(max(t_len - p, 1))
    cov_hac = dof_scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov_hac), 1e-24))

    tstats = beta / se
    alpha_daily = float(beta[0])
    alpha_ann = alpha_daily * annualization
    alpha_se = float(se[0])
    alpha_tstat = float(tstats[0])
    df_resid = max(t_len - p, 1)
    alpha_pvalue = float(2.0 * (1.0 - stats.t.cdf(abs(alpha_tstat), df=df_resid)))

    ss_res = float(np.sum(np.square(resid)))
    ss_tot = float(np.sum(np.square(y - np.mean(y))))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0

    return {
        "alpha_daily": alpha_daily,
        "alpha_annualized": alpha_ann,
        "alpha_se": alpha_se,
        "alpha_tstat": alpha_tstat,
        "alpha_pvalue": alpha_pvalue,
        "r_squared": r_squared,
        "betas": {col: float(beta[idx + 1]) for idx, col in enumerate(factor_cols)},
        "factor_tstats": {col: float(tstats[idx + 1]) for idx, col in enumerate(factor_cols)},
        "n_obs": int(t_len),
        "nw_lags": int(lags),
    }

"""Unified single-stage Ledoit-Wolf shrinkage alpha-tilted portfolio optimizer.

Tailored to the locked Stage 1 ($10k-$25k) mandate:
- Selects 15-35 long equity names ranked by cross-sectional alpha score.
- Sizes a SPY beta hedge leg (`is_hedge=True`) to hit target net beta.
- Enforces single-name <= 5%, sector <= 20%, and total gross leverage <= 1.50x
  in a single convex SLSQP mean-variance solve with Ledoit-Wolf shrinkage.
- Provides a discrete no-trade rebalancing band filter to suppress commission drag.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from cupel.config import CupelSettings
from cupel.schemas import HEDGE_TICKER, AlphaPrediction, PortfolioWeight

DEFAULT_HEDGE_PERMATICKER = 200001
_EPS = 1e-9


def _extract_returns_matrix(
    selected: Sequence[AlphaPrediction],
    returns_history: pl.DataFrame
    | Mapping[str, Sequence[float]]
    | Mapping[int, Sequence[float]]
    | np.ndarray,
    spy_returns: Sequence[float] | np.ndarray | None,
    hedge_ticker: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract aligned `(T, N)` equity return matrix and optional `(T,)` SPY returns."""
    n = len(selected)
    spy_arr: np.ndarray | None = (
        np.asarray(spy_returns, dtype=np.float64) if spy_returns is not None else None
    )

    if isinstance(returns_history, np.ndarray):
        mat = np.asarray(returns_history, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D returns array, got shape {mat.shape}")
        if mat.shape[1] != n:
            raise ValueError(
                f"returns_history column count ({mat.shape[1]}) does not match "
                f"selected equities ({n})"
            )
        return mat, spy_arr

    if isinstance(returns_history, pl.DataFrame):
        df = returns_history
        # Support long-format panel with date + (ticker or permaticker) + return/closeadj
        if {"date", "return"}.issubset(df.columns) and (
            "ticker" in df.columns or "permaticker" in df.columns
        ):
            key_col = "ticker" if "ticker" in df.columns else "permaticker"
            pivoted = (
                df.select(["date", key_col, "return"])
                .pivot(on=key_col, index="date", values="return", aggregate_function="last")
                .sort("date")
            )
            df = pivoted.drop("date")
        elif "date" in df.columns:
            df = df.drop("date")

        cols: list[np.ndarray] = []
        t_len = df.height
        for pred in selected:
            if pred.ticker in df.columns:
                series = df[pred.ticker].to_numpy().astype(np.float64, copy=False)
            elif str(pred.permaticker) in df.columns:
                series = df[str(pred.permaticker)].to_numpy().astype(np.float64, copy=False)
            else:
                series = np.zeros(t_len, dtype=np.float64)
            cols.append(np.nan_to_num(series, nan=0.0, posinf=0.0, neginf=0.0))

        mat = np.column_stack(cols) if cols and t_len > 0 else np.empty((0, n), dtype=np.float64)
        if spy_arr is None and hedge_ticker in df.columns:
            spy_arr = np.nan_to_num(
                df[hedge_ticker].to_numpy().astype(np.float64, copy=False),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        return mat, spy_arr

    if isinstance(returns_history, Mapping):
        series_list: list[np.ndarray] = []
        lengths: list[int] = []
        for pred in selected:
            raw = returns_history.get(pred.ticker)
            if raw is None:
                raw = returns_history.get(pred.permaticker)  # type: ignore[arg-type]
            if raw is not None:
                arr = np.nan_to_num(
                    np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
                )
                lengths.append(len(arr))
                series_list.append(arr)
            else:
                series_list.append(np.array([], dtype=np.float64))

        if spy_arr is None and hedge_ticker in returns_history:
            spy_arr = np.nan_to_num(
                np.asarray(returns_history[hedge_ticker], dtype=np.float64),  # type: ignore[index]
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

        if not lengths:
            return np.empty((0, n), dtype=np.float64), spy_arr

        min_len = min(lengths)
        if spy_arr is not None and len(spy_arr) > 0:
            min_len = min(min_len, len(spy_arr))
            spy_arr = spy_arr[-min_len:]

        aligned = [
            s[-min_len:] if len(s) >= min_len else np.zeros(min_len, dtype=np.float64)
            for s in series_list
        ]
        return np.column_stack(aligned), spy_arr

    raise TypeError(f"Unsupported returns_history type: {type(returns_history)!r}")


def _estimate_ledoit_wolf_cov(
    returns_mat: np.ndarray,
    selected: Sequence[AlphaPrediction],
    spy_arr: np.ndarray | None,
    horizon_days: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Ledoit-Wolf shrinkage covariance for equities + SPY hedge."""
    n = len(selected)
    fallback_vols = np.array(
        [max(p.vol_20d, 0.08) / math.sqrt(252.0 / horizon_days) for p in selected],
        dtype=np.float64,
    )

    use_spy_in_lw = (
        spy_arr is not None
        and returns_mat.shape[0] >= 15
        and len(spy_arr) == returns_mat.shape[0]
        and float(np.std(spy_arr)) > 1e-8
    )

    if returns_mat.shape[0] >= 15 and returns_mat.shape[1] == n:
        # Ensure no completely constant columns cause numerical degeneracy
        col_stds = np.std(returns_mat, axis=0)
        clean_mat = returns_mat.copy()
        if np.any(col_stds < 1e-10):
            rng = np.random.default_rng(0)
            for j in np.where(col_stds < 1e-10)[0]:
                daily_vol = max(selected[j].vol_20d, 0.15) / math.sqrt(252.0)
                clean_mat[:, j] = rng.normal(0.0, daily_vol, size=returns_mat.shape[0])

        if use_spy_in_lw and spy_arr is not None:
            joint = np.column_stack([clean_mat, spy_arr])
            lw = LedoitWolf(assume_centered=False).fit(joint)
            cov_full = np.asarray(lw.covariance_, dtype=np.float64) * float(horizon_days)
            cov_full = 0.5 * (cov_full + cov_full.T) + np.eye(n + 1) * 1e-7
            # OLS beta from shrinkage covariance: Cov(r_i, r_spy) / Var(r_spy)
            spy_var = max(float(cov_full[n, n]), 1e-8)
            betas = np.clip(cov_full[:n, n] / spy_var, 0.0, 3.0)
            return cov_full, betas

        lw = LedoitWolf(assume_centered=False).fit(clean_mat)
        cov_eq = np.asarray(lw.covariance_, dtype=np.float64) * float(horizon_days)
        cov_eq = 0.5 * (cov_eq + cov_eq.T) + np.eye(n) * 1e-7
    else:
        cov_eq = np.diag(fallback_vols**2) + np.eye(n) * 1e-7

    # Construct synthetic (n+1)x(n+1) covariance block when SPY return series is unavailable
    betas = np.ones(n, dtype=np.float64)
    spy_var_horizon = (0.16**2) * (float(horizon_days) / 252.0)
    cov_full = np.zeros((n + 1, n + 1), dtype=np.float64)
    cov_full[:n, :n] = cov_eq
    cov_full[:n, n] = betas * spy_var_horizon * 0.6
    cov_full[n, :n] = cov_full[:n, n]
    cov_full[n, n] = spy_var_horizon
    # Guarantee positive semi-definiteness via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(cov_full)
    eigvals = np.maximum(eigvals, 1e-7)
    cov_full = (eigvecs * eigvals) @ eigvecs.T
    cov_full = 0.5 * (cov_full + cov_full.T)
    return cov_full, betas


def _select_candidates(
    predictions: Sequence[AlphaPrediction],
    settings: CupelSettings,
    target_positions: int | None,
    hedge_ticker: str,
) -> list[AlphaPrediction]:
    """Rank eligible equities by alpha score and select `min_positions..max_positions` names."""
    dedup: dict[int, AlphaPrediction] = {}
    for pred in predictions:
        if pred.ticker.upper() == hedge_ticker.upper():
            continue
        if not (math.isfinite(pred.score) and math.isfinite(pred.expected_return)):
            continue
        existing = dedup.get(pred.permaticker)
        if existing is None or pred.score > existing.score:
            dedup[pred.permaticker] = pred

    ranked = sorted(
        dedup.values(),
        key=lambda p: (-p.score, -p.expected_return, p.permaticker),
    )

    if len(ranked) < settings.min_positions:
        raise ValueError(
            f"Need at least min_positions={settings.min_positions} eligible equities, "
            f"got {len(ranked)}."
        )

    desired_n = settings.max_positions if target_positions is None else int(target_positions)
    desired_n = max(settings.min_positions, min(settings.max_positions, desired_n, len(ranked)))

    # Sector-aware top-K selection so no single sector starves the feasible budget
    max_names_per_sector = max(
        1,
        int(math.ceil(settings.max_sector_weight / settings.max_single_weight)) + 2,
    )
    selected: list[AlphaPrediction] = []
    deferred: list[AlphaPrediction] = []
    sector_counts: dict[str, int] = {}

    for pred in ranked:
        if len(selected) >= desired_n:
            break
        cnt = sector_counts.get(pred.sector, 0)
        if cnt < max_names_per_sector:
            selected.append(pred)
            sector_counts[pred.sector] = cnt + 1
        else:
            deferred.append(pred)

    for pred in deferred:
        if len(selected) >= desired_n:
            break
        selected.append(pred)

    return selected


def optimize_portfolio(
    predictions: Sequence[AlphaPrediction],
    returns_history: pl.DataFrame
    | Mapping[str, Sequence[float]]
    | Mapping[int, Sequence[float]]
    | np.ndarray,
    *,
    settings: CupelSettings | None = None,
    spy_returns: Sequence[float] | np.ndarray | None = None,
    asset_betas: Mapping[str, float] | Mapping[int, float] | None = None,
    target_net_beta: float = 0.30,
    risk_aversion: float = 2.0,
    long_gross_target: float = 1.0,
    target_positions: int | None = None,
    hedge_ticker: str = HEDGE_TICKER,
    hedge_permaticker: int = DEFAULT_HEDGE_PERMATICKER,
    rebalance_date: date | None = None,
) -> list[PortfolioWeight]:
    """Run single-stage Ledoit-Wolf mean-variance optimization with SPY beta hedge.

    Enforces:
    - 15-35 long equity names (`settings.min_positions <= n <= settings.max_positions`)
    - Single-name equity weight `<= settings.max_single_weight` (default 5%)
    - Sector weight `<= settings.max_sector_weight` (default 20%)
    - Total gross leverage (long equities + |SPY hedge|) `<= settings.max_gross_leverage` (1.50x)
    - Net portfolio beta `~= target_net_beta` via a `SPY` hedge leg (`is_hedge=True`).
    """
    cfg = settings or CupelSettings()
    if risk_aversion <= 0.0:
        raise ValueError(f"risk_aversion must be > 0, got {risk_aversion}")
    if long_gross_target <= 0.0 or long_gross_target > cfg.max_gross_leverage:
        raise ValueError(
            f"long_gross_target ({long_gross_target}) must be in (0, {cfg.max_gross_leverage}]"
        )

    selected = _select_candidates(predictions, cfg, target_positions, hedge_ticker)
    n = len(selected)
    as_of = rebalance_date or selected[0].date

    returns_mat, spy_arr = _extract_returns_matrix(
        selected, returns_history, spy_returns, hedge_ticker
    )
    cov_full, est_betas = _estimate_ledoit_wolf_cov(returns_mat, selected, spy_arr)

    betas = est_betas.copy()
    if asset_betas is not None:
        for i, pred in enumerate(selected):
            if pred.ticker in asset_betas:
                betas[i] = float(asset_betas[pred.ticker])  # type: ignore[index]
            elif pred.permaticker in asset_betas:
                betas[i] = float(asset_betas[pred.permaticker])  # type: ignore[index]

    # Build expected return vector; fall back to score-derived alpha if expected_returns are flat
    mu_eq = np.array([p.expected_return for p in selected], dtype=np.float64)
    if float(np.std(mu_eq)) < 1e-10:
        scores = np.array([p.score for p in selected], dtype=np.float64)
        score_std = float(np.std(scores))
        if score_std > 1e-10:
            mu_eq = 0.01 + 0.01 * ((scores - float(np.mean(scores))) / score_std)
        else:
            mu_eq = np.full(n, 0.01, dtype=np.float64)

    # Compute sector index groups and maximum feasible long exposure
    sector_indices: dict[str, list[int]] = {}
    for idx, pred in enumerate(selected):
        sector_indices.setdefault(pred.sector, []).append(idx)

    sector_capacity = sum(
        min(cfg.max_sector_weight, len(idxs) * cfg.max_single_weight)
        for idxs in sector_indices.values()
    )
    avg_beta = max(float(np.mean(betas)), 0.25)
    # Maximum long gross L such that L + |L * avg_beta - target_net_beta| <= max_gross_leverage
    leverage_capped_long = (cfg.max_gross_leverage + target_net_beta) / (1.0 + avg_beta)
    feasible_long_cap = min(long_gross_target, sector_capacity, leverage_capped_long)
    feasible_long_cap = max(feasible_long_cap, min(sector_capacity, 0.50))

    # Ensure at least min_positions names stay active with meaningful weight
    min_active_floor = min(
        cfg.max_single_weight * 0.25,
        (feasible_long_cap / float(n)) * 0.35,
    )
    min_active_floor = max(min_active_floor, 0.002)

    # Decision vector x = [w_0, ..., w_{n-1}, h_long, h_short] where w_spy = h_long - h_short.
    # Splitting w_spy keeps |w_spy| = h_long + h_short linear and smooth for SLSQP.
    def _full_weights(x: np.ndarray) -> np.ndarray:
        w_full = np.empty(n + 1, dtype=np.float64)
        w_full[:n] = x[:n]
        w_full[n] = x[n] - x[n + 1]
        return w_full

    hedge_reg = 1e-6

    def objective(x: np.ndarray) -> float:
        wf = _full_weights(x)
        var = float(wf @ cov_full @ wf)
        alpha = float(mu_eq @ x[:n])
        return 0.5 * risk_aversion * var - alpha + hedge_reg * float(x[n] + x[n + 1])

    def objective_jac(x: np.ndarray) -> np.ndarray:
        wf = _full_weights(x)
        grad_full = risk_aversion * (cov_full @ wf)
        grad = np.empty(n + 2, dtype=np.float64)
        grad[:n] = grad_full[:n] - mu_eq
        grad[n] = grad_full[n] + hedge_reg
        grad[n + 1] = -grad_full[n] + hedge_reg
        return grad

    # Small safety buffer (1e-5) inside hard caps so post-solve floats never exceed limits
    cap_margin = 1e-5
    single_cap = max(cfg.max_single_weight - cap_margin, min_active_floor)
    sector_cap = max(cfg.max_sector_weight - cap_margin, min_active_floor)
    gross_cap = cfg.max_gross_leverage - cap_margin

    # Put a small positive lower bound on the top min_positions names so count >= min_positions
    bounds: list[tuple[float, float]] = []
    for i in range(n):
        lb = min_active_floor if i < cfg.min_positions else 0.0
        bounds.append((lb, single_cap))
    bounds.append((0.0, gross_cap))  # h_long
    bounds.append((0.0, gross_cap))  # h_short

    # 15 names at the 5% cap can deploy at most 75%. The invested-capital floor yields
    # to that single-name capacity so the solver is not asked for an infeasible book.
    single_name_capacity = float(n) * cfg.max_single_weight
    min_long_invested = min(
        feasible_long_cap * 0.80,
        sector_capacity * 0.90,
        single_name_capacity,
    )

    constraints: list[dict[str, object]] = [
        # Total gross leverage <= max_gross_leverage
        {
            "type": "ineq",
            "fun": lambda x: gross_cap - float(np.sum(x[:n]) + x[n] + x[n + 1]),
            "jac": lambda x: np.full(n + 2, -1.0, dtype=np.float64),
        },
        # Long gross <= long_gross_target
        {
            "type": "ineq",
            "fun": lambda x: long_gross_target - float(np.sum(x[:n])),
            "jac": lambda x: np.concatenate([np.full(n, -1.0), np.zeros(2)]),
        },
        # Minimum invested long capital so portfolio stays meaningfully deployed
        {
            "type": "ineq",
            "fun": lambda x: float(np.sum(x[:n])) - min_long_invested,
            "jac": lambda x: np.concatenate([np.ones(n), np.zeros(2)]),
        },
        # Net beta equality: sum(beta_i * w_i) + h_long - h_short == target_net_beta
        {
            "type": "eq",
            "fun": lambda x: float(betas @ x[:n] + x[n] - x[n + 1] - target_net_beta),
            "jac": lambda x: np.concatenate([betas, np.array([1.0, -1.0])]),
        },
    ]

    # Sector caps: sum_{i in s} w_i <= max_sector_weight
    for idxs in sector_indices.values():
        idx_arr = np.array(idxs, dtype=np.intp)
        jac_vec = np.zeros(n + 2, dtype=np.float64)
        jac_vec[idx_arr] = -1.0
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, ia=idx_arr: sector_cap - float(np.sum(x[ia])),
                "jac": lambda x, jv=jac_vec: jv,
            }
        )

    # Construct strictly feasible initial guess
    w0 = np.zeros(n, dtype=np.float64)
    init_long_target = min(feasible_long_cap * 0.90, n * single_cap)
    # Allocate greedily within sector & single-name caps
    per_name = min(single_cap * 0.9, init_long_target / float(n))
    for i in range(n):
        w0[i] = max(bounds[i][0], per_name)
    for idxs in sector_indices.values():
        s_sum = float(np.sum(w0[idxs]))
        if s_sum > sector_cap:
            scale = (sector_cap * 0.98) / s_sum
            for idx in idxs:
                w0[idx] = max(bounds[idx][0], w0[idx] * scale)
    beta0 = float(betas @ w0)
    spy0 = target_net_beta - beta0
    h_long0 = max(spy0, 0.0)
    h_short0 = max(-spy0, 0.0)
    x0 = np.concatenate([w0, np.array([h_long0, h_short0], dtype=np.float64)])

    res = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=objective_jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 400},
    )

    optimize_portfolio.last_solver_success = bool(res.success)  # type: ignore[attr-defined]
    optimize_portfolio.last_solver_message = str(res.message)  # type: ignore[attr-defined]
    sol = res.x if res.success and res.x is not None and np.all(np.isfinite(res.x)) else x0
    w_long = np.clip(sol[:n], 0.0, cfg.max_single_weight)

    # Zero out sub-basis-point dust weights while preserving min_positions
    dust_cutoff = 1e-4
    active_mask = w_long >= dust_cutoff
    if int(np.sum(active_mask)) < cfg.min_positions:
        top_idx = np.argsort(-w_long)[: cfg.min_positions]
        active_mask = np.zeros(n, dtype=bool)
        active_mask[top_idx] = True
    w_long = np.where(active_mask, w_long, 0.0)

    # Enforce sector caps post-cleanup
    for idxs in sector_indices.values():
        s_sum = float(np.sum(w_long[idxs]))
        if s_sum > cfg.max_sector_weight:
            w_long[idxs] *= (cfg.max_sector_weight - 1e-6) / s_sum

    # Recompute exact SPY beta hedge and enforce total gross leverage cap
    port_beta = float(betas @ w_long)
    w_spy = float(target_net_beta - port_beta)
    total_gross = float(np.sum(np.abs(w_long))) + abs(w_spy)
    if total_gross > cfg.max_gross_leverage:
        # Jointly scale long book so long + |hedge| <= max_gross_leverage
        long_sum = float(np.sum(w_long))
        if w_spy < 0.0 and (long_sum + port_beta) > _EPS:
            # L * scale + (port_beta * scale - target_net_beta) = gross_cap
            scale = (gross_cap + target_net_beta) / (long_sum + port_beta)
            scale = max(0.0, min(1.0, scale))
            w_long *= scale
            port_beta = float(betas @ w_long)
            w_spy = float(target_net_beta - port_beta)
        else:
            scale = gross_cap / total_gross
            w_long *= scale
            w_spy *= scale

    weights: list[PortfolioWeight] = []
    for i, pred in enumerate(selected):
        w_val = float(w_long[i])
        if w_val <= _EPS:
            continue
        weights.append(
            PortfolioWeight(
                date=as_of,
                permaticker=pred.permaticker,
                ticker=pred.ticker,
                target_weight=round(w_val, 6),
                side="long",
                is_hedge=False,
            )
        )

    # Always emit the SPY hedge leg explicitly (even if flat at 0.0)
    w_spy_rounded = round(w_spy, 6)
    spy_side: str = (
        "long" if w_spy_rounded > _EPS else ("short" if w_spy_rounded < -_EPS else "flat")
    )
    weights.append(
        PortfolioWeight(
            date=as_of,
            permaticker=hedge_permaticker,
            ticker=hedge_ticker,
            target_weight=0.0 if spy_side == "flat" else w_spy_rounded,
            side=spy_side,  # type: ignore[arg-type]
            is_hedge=True,
        )
    )

    return weights


def apply_no_trade_bands(
    current_weights: Sequence[PortfolioWeight] | Mapping[str, float],
    target_weights: Sequence[PortfolioWeight],
    band_bps: float = 50.0,
) -> list[PortfolioWeight]:
    """Suppress weight changes whose absolute delta is within `band_bps` (default 50 bps).

    Reduces unnecessary turnover and IBKR Pro $0.35 minimum commission drag on small accounts.
    """
    if band_bps < 0.0:
        raise ValueError(f"band_bps must be >= 0, got {band_bps}")
    band = band_bps / 10_000.0

    curr_by_ticker: dict[str, float] = {}
    curr_meta: dict[str, PortfolioWeight] = {}
    if isinstance(current_weights, Mapping):
        for ticker, weight in current_weights.items():
            curr_by_ticker[str(ticker)] = float(weight)
    else:
        for pw in current_weights:
            curr_by_ticker[pw.ticker] = float(pw.target_weight)
            curr_meta[pw.ticker] = pw

    filtered: list[PortfolioWeight] = []
    seen_tickers: set[str] = set()

    for tgt in target_weights:
        seen_tickers.add(tgt.ticker)
        curr_w = curr_by_ticker.get(tgt.ticker, 0.0)
        delta = abs(tgt.target_weight - curr_w)
        final_w = curr_w if delta <= band else tgt.target_weight
        final_w = round(final_w, 6)
        side = "long" if final_w > _EPS else ("short" if final_w < -_EPS else "flat")
        filtered.append(
            PortfolioWeight(
                date=tgt.date,
                permaticker=tgt.permaticker,
                ticker=tgt.ticker,
                target_weight=0.0 if side == "flat" else final_w,
                side=side,  # type: ignore[arg-type]
                is_hedge=tgt.is_hedge,
            )
        )

    # Preserve held positions not in target_weights if closing them is within the no-trade band
    if curr_meta:
        as_of = target_weights[0].date if target_weights else next(iter(curr_meta.values())).date
        for ticker, pw in curr_meta.items():
            if ticker in seen_tickers:
                continue
            if abs(pw.target_weight) <= band and abs(pw.target_weight) > _EPS:
                filtered.append(
                    PortfolioWeight(
                        date=as_of,
                        permaticker=pw.permaticker,
                        ticker=pw.ticker,
                        target_weight=round(pw.target_weight, 6),
                        side=pw.side,
                        is_hedge=pw.is_hedge,
                    )
                )

    return filtered

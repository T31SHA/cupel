"""Fast vectorized daily panel backtest simulator with realistic transaction costs (Phase 1).

Models:
  - Strict T+1 close execution (signals formed at close `t` trade at close `t+1`, earning
    close-to-close returns starting `t+2`, aligning with `[t+1, t+1+H]` targets).
  - Square-root market impact: `eta * daily_vol * sqrt(Q / ADV)`.
  - IBKR Pro tiered commissions: `max($0.35, $0.0035 * shares)` per traded security & hedge leg.
  - SPY beta hedge leg with short borrow/financing drag.
  - Survivorship-free delisting handling (positions liquidate at last observed terminal bar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from cupel.config import CupelSettings
from cupel.portfolio.optimizer import optimize_portfolio
from cupel.schemas import HEDGE_TICKER, AlphaPrediction

TRADING_DAYS_PER_YEAR = 252.0
SQRT_252 = math.sqrt(TRADING_DAYS_PER_YEAR)


@dataclass
class BacktestResult:
    """Output of `run_panel_backtest` with daily time series and annualized summary metrics."""

    daily_results: pl.DataFrame
    daily_returns: np.ndarray
    dates: list[date]
    cagr: float
    annualized_vol: float
    net_sharpe: float
    gross_sharpe: float
    max_drawdown: float
    annual_turnover: float
    total_commission_usd: float
    total_impact_usd: float
    total_hedge_drag_usd: float
    final_equity: float


def _pivot_to_matrix(
    df: pl.DataFrame,
    dates: list[date],
    perms: list[int],
    value_col: str,
) -> np.ndarray:
    """Fast vectorized scatter from long Polars DataFrame into `(T, N)` float64 NumPy matrix."""
    t_len = len(dates)
    n_len = len(perms)
    mat = np.full((t_len, n_len), np.nan, dtype=np.float64)
    if df.is_empty():
        return mat

    date_map = pl.DataFrame({"date": dates, "__t": np.arange(t_len, dtype=np.int64)})
    perm_map = pl.DataFrame({"permaticker": perms, "__i": np.arange(n_len, dtype=np.int64)})

    mapped = (
        df.select(["date", "permaticker", pl.col(value_col).cast(pl.Float64).alias("__v")])
        .join(date_map, on="date", how="inner")
        .join(perm_map, on="permaticker", how="inner")
    )
    if mapped.is_empty():
        return mat

    t_idx = mapped["__t"].to_numpy()
    i_idx = mapped["__i"].to_numpy()
    vals = mapped["__v"].to_numpy().astype(np.float64, copy=False)
    mat[t_idx, i_idx] = vals
    return mat


def _prepare_spy_series(
    dates: list[date],
    spy_prices: pl.DataFrame | None,
    eq_ret_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(spy_ret, spy_px, spy_adv, spy_dvol)` arrays aligned to `dates`."""
    t_len = len(dates)
    if spy_prices is not None and not spy_prices.is_empty():
        px_col = "closeadj" if "closeadj" in spy_prices.columns else "close"
        spy_df = (
            spy_prices.sort("date")
            .unique(subset=["date"], keep="last")
            .with_columns(
                [
                    pl.col(px_col).cast(pl.Float64).alias("__px"),
                    pl.col("volume").cast(pl.Float64).alias("__vol")
                    if "volume" in spy_prices.columns
                    else pl.lit(50_000_000.0).alias("__vol"),
                ]
            )
            .with_columns(
                [
                    (pl.col("__px") / pl.col("__px").shift(1) - 1.0).alias("__ret"),
                    (pl.col("__px") * pl.col("__vol"))
                    .rolling_mean(window_size=20, min_samples=1)
                    .alias("__adv"),
                ]
            )
            .with_columns(
                pl.col("__ret")
                .rolling_std(window_size=20, min_samples=5)
                .fill_null(0.01)
                .alias("__dvol")
            )
        )
        cal = pl.DataFrame({"date": dates}).join(
            spy_df.select(["date", "__px", "__ret", "__adv", "__dvol"]),
            on="date",
            how="left",
        )
        spy_px = cal["__px"].fill_null(strategy="forward").fill_null(400.0).to_numpy()
        spy_ret = cal["__ret"].fill_null(0.0).fill_nan(0.0).to_numpy()
        spy_adv = cal["__adv"].fill_null(strategy="forward").fill_null(2.0e10).to_numpy()
        spy_dvol = cal["__dvol"].fill_null(strategy="forward").fill_null(0.01).to_numpy()
        return (
            spy_ret.astype(np.float64, copy=False),
            spy_px.astype(np.float64, copy=False),
            spy_adv.astype(np.float64, copy=False),
            spy_dvol.astype(np.float64, copy=False),
        )

    # Fallback: equal-weight cross-sectional market proxy
    with np.errstate(all="ignore"):
        proxy_ret = np.nanmean(eq_ret_mat, axis=1)
    proxy_ret = np.where(np.isfinite(proxy_ret), proxy_ret, 0.0)
    proxy_px = 400.0 * np.exp(np.cumsum(proxy_ret))
    proxy_adv = np.full(t_len, 2.0e10, dtype=np.float64)
    proxy_dvol = np.full(t_len, 0.01, dtype=np.float64)
    return proxy_ret, proxy_px, proxy_adv, proxy_dvol


def expected_backtest_slippage_bps(
    *,
    quantity: float,
    price: float,
    adv_dollar: float,
    daily_vol: float,
    impact_eta: float = 0.1,
) -> float:
    """Phase 1 square-root impact in bps: `eta * daily_vol * sqrt(trade_usd / ADV)`."""
    trade_usd = abs(float(quantity)) * max(float(price), 0.0)
    participation = trade_usd / max(float(adv_dollar), 1.0)
    impact_rate = min(
        float(impact_eta) * max(float(daily_vol), 0.0) * math.sqrt(participation),
        0.05,
    )
    return round(impact_rate * 10_000.0, 6)


def _optimizer_target_weights(
    *,
    predictions_df: pl.DataFrame,
    prices_df: pl.DataFrame,
    as_of: date,
    perms: list[int],
    settings: CupelSettings,
    spy_prices: pl.DataFrame | None,
) -> tuple[np.ndarray | None, float]:
    """Build Stage 1 optimizer weights for one rebalance date."""
    day = predictions_df.filter(pl.col("date") == as_of)
    if day.is_empty():
        return None, 0.0
    signals: list[AlphaPrediction] = []
    for row in day.iter_rows(named=True):
        score = row.get("score")
        if score is None or not np.isfinite(float(score)):
            continue
        signals.append(
            AlphaPrediction(
                date=as_of,
                permaticker=int(row["permaticker"]),
                ticker=str(row.get("ticker") or row["permaticker"]),
                score=float(score),
                expected_return=float(row.get("expected_return") or float(score) * 0.01),
                vol_20d=max(float(row.get("vol_20d") or 0.20), 0.0),
                sector=str(row.get("sector") or "Unknown"),
                model_id=str(row.get("model_id") or "allocator"),
            )
        )
    if len(signals) < settings.min_positions:
        return None, 0.0

    px_col = "closeadj" if "closeadj" in prices_df.columns else "close"
    hist = (
        prices_df.filter(pl.col("date") <= as_of)
        .select(["date", "ticker", px_col])
        .sort(["ticker", "date"])
        .with_columns(pl.col(px_col).pct_change().over("ticker").fill_null(0.0).alias("ret"))
        .select(["date", "ticker", "ret"])
        .pivot(on="ticker", index="date", values="ret", aggregate_function="last")
        .sort("date")
        .tail(252)
    )
    spy_ret = None
    if spy_prices is not None and not spy_prices.is_empty():
        spy_hist = (
            spy_prices.filter(pl.col("date") <= as_of)
            .sort("date")
            .with_columns(
                pl.col(px_col if px_col in spy_prices.columns else "close")
                .pct_change()
                .fill_null(0.0)
                .alias("spy_ret")
            )
            .tail(hist.height)
        )
        if spy_hist.height == hist.height:
            spy_ret = spy_hist["spy_ret"].to_numpy()

    try:
        weights = optimize_portfolio(
            signals,
            hist,
            settings=settings,
            spy_returns=spy_ret,
            rebalance_date=as_of,
        )
    except ValueError:
        return None, 0.0

    perm_index = {perm: i for i, perm in enumerate(perms)}
    next_w = np.zeros(len(perms), dtype=np.float64)
    spy_w = 0.0
    for weight in weights:
        if weight.is_hedge:
            spy_w = float(weight.target_weight)
            continue
        idx = perm_index.get(int(weight.permaticker))
        if idx is not None:
            next_w[idx] = float(weight.target_weight)
    return next_w, spy_w


def run_panel_backtest(
    predictions_df: pl.DataFrame,
    prices_df: pl.DataFrame,
    *,
    spy_prices: pl.DataFrame | None = None,
    capital_usd: float = 20_000.0,
    top_k: int = 25,
    rebalance_every: int = 5,
    spy_hedge_beta: float = 0.8,
    impact_eta: float = 0.1,
    spy_borrow_annual_bps: float = 30.0,
    min_rebalance_dw: float = 0.005,
    use_optimizer: bool = False,
    settings: CupelSettings | None = None,
    exposure_by_date: dict[date, float] | None = None,
) -> BacktestResult:
    """Run a fast vectorized daily panel backtest with market impact, IBKR Pro fees, & SPY hedge.

    Parameters
    ----------
    predictions_df:
        Polars DataFrame with at least `date`, `permaticker`, `score`.
    prices_df:
        Polars DataFrame with at least `date`, `permaticker`, `closeadj` (or `close`), `volume`.
    spy_prices:
        Optional SPY daily price frame for the short market hedge leg. If omitted, checks for
        `ticker == "SPY"` inside `prices_df` before falling back to an equal-weight proxy.
    capital_usd:
        Initial portfolio equity in USD (default $20,000 Stage 1 mandate).
    top_k:
        Number of highest-scored equities held equally weighted on each rebalance.
    rebalance_every:
        Rebalance cadence in trading days (default 5 = weekly).
    spy_hedge_beta:
        Short SPY notional as a fraction of NAV (default 0.80).
    impact_eta:
        Square-root market impact coefficient `eta` in `eta * daily_vol * sqrt(Q / ADV)`.
    spy_borrow_annual_bps:
        Annualized short borrow & financing drag on the SPY hedge leg in basis points.
    """
    if capital_usd <= 0.0:
        raise ValueError(f"capital_usd must be > 0, got {capital_usd}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if rebalance_every < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every}")
    if predictions_df.is_empty() or prices_df.is_empty():
        raise ValueError("predictions_df and prices_df must be non-empty.")

    px_col = "closeadj" if "closeadj" in prices_df.columns else "close"

    # Extract SPY from prices_df if spy_prices not explicitly supplied
    eq_prices = prices_df
    resolved_spy = spy_prices
    if "ticker" in prices_df.columns:
        if resolved_spy is None:
            spy_candidate = prices_df.filter(pl.col("ticker") == HEDGE_TICKER)
            if not spy_candidate.is_empty():
                resolved_spy = spy_candidate
        eq_prices = prices_df.filter(pl.col("ticker") != HEDGE_TICKER)

    # Precompute strictly backward-looking 20d ADV and 20d daily volatility on full price history
    eq_enriched = (
        eq_prices.sort(["permaticker", "date"])
        .with_columns(
            [
                pl.col(px_col).cast(pl.Float64).alias("__px"),
                pl.col("volume").cast(pl.Float64).alias("__vol"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("__px") / pl.col("__px").shift(1).over("permaticker") - 1.0
                ).alias("__ret"),
                (pl.col("__px") * pl.col("__vol"))
                .rolling_mean(window_size=20, min_samples=1)
                .over("permaticker")
                .alias("__adv"),
            ]
        )
        .with_columns(
            pl.col("__ret")
            .rolling_std(window_size=20, min_samples=5)
            .over("permaticker")
            .fill_null(0.015)
            .clip(0.002, 0.25)
            .alias("__dvol")
        )
    )

    min_pred_date = predictions_df["date"].min()
    max_pred_date = predictions_df["date"].max()
    assert isinstance(min_pred_date, date) and isinstance(max_pred_date, date)

    sim_prices = eq_enriched.filter(
        (pl.col("date") >= min_pred_date) & (pl.col("date") <= max_pred_date)
    )
    dates = sim_prices["date"].unique().sort().to_list()
    perms = sorted(
        set(sim_prices["permaticker"].unique().to_list())
        & set(predictions_df["permaticker"].unique().to_list())
    )
    if len(dates) < 3 or not perms:
        raise ValueError("Insufficient overlapping dates/securities between predictions & prices.")

    px_mat = _pivot_to_matrix(sim_prices, dates, perms, "__px")
    ret_mat = _pivot_to_matrix(sim_prices, dates, perms, "__ret")
    adv_mat = _pivot_to_matrix(sim_prices, dates, perms, "__adv")
    dvol_mat = _pivot_to_matrix(sim_prices, dates, perms, "__dvol")
    score_mat = _pivot_to_matrix(predictions_df, dates, perms, "score")

    spy_ret, spy_px, spy_adv, spy_dvol = _prepare_spy_series(dates, resolved_spy, ret_mat)

    t_len = len(dates)
    n_len = len(perms)

    w = np.zeros(n_len, dtype=np.float64)
    w_spy = 0.0
    equity = float(capital_usd)

    pending_target_w: np.ndarray | None = None
    pending_target_spy: float | None = None
    days_since_rebal = rebalance_every

    gross_rets = np.zeros(t_len, dtype=np.float64)
    net_rets = np.zeros(t_len, dtype=np.float64)
    hedge_rets = np.zeros(t_len, dtype=np.float64)
    cost_rets = np.zeros(t_len, dtype=np.float64)
    comm_arr = np.zeros(t_len, dtype=np.float64)
    impact_arr = np.zeros(t_len, dtype=np.float64)
    hedge_drag_arr = np.zeros(t_len, dtype=np.float64)
    turnover_arr = np.zeros(t_len, dtype=np.float64)
    equity_arr = np.zeros(t_len, dtype=np.float64)

    daily_borrow_rate = (spy_borrow_annual_bps / 10_000.0) / TRADING_DAYS_PER_YEAR

    for t in range(t_len):
        px_t = px_mat[t]
        ret_t = ret_mat[t]
        adv_t = adv_mat[t]
        dvol_t = dvol_mat[t]
        alive_t = np.isfinite(px_t) & (px_t > 0.0)

        # 1. Realize overnight close-to-close return on held positions
        safe_ret_t = np.where(alive_t & np.isfinite(ret_t), ret_t, 0.0)
        eq_ret_t = float(np.dot(w, safe_ret_t))
        h_ret_t = float(w_spy * spy_ret[t])
        g_ret_t = eq_ret_t + h_ret_t

        equity_gross = max(equity * (1.0 + g_ret_t), 1e-6)
        denom = max(1.0 + g_ret_t, 1e-6)

        # Drift weights into end-of-day pre-trade weights; delisted positions exit to cash
        w_pre = np.where(alive_t, w * (1.0 + safe_ret_t) / denom, 0.0)
        w_spy_pre = w_spy * (1.0 + spy_ret[t]) / denom

        # Liquidation commission for any position that delisted right before day t
        delisted_held = (w > 1e-9) & (~alive_t)
        comm_t = float(np.sum(delisted_held) * 0.35) if np.any(delisted_held) else 0.0
        impact_t = 0.0
        turnover_t = float(0.5 * np.sum(w[delisted_held])) if np.any(delisted_held) else 0.0

        # Short SPY borrow/financing drag
        h_drag_t = abs(w_spy) * equity * daily_borrow_rate

        # 2. Execute T+1 pending rebalance orders at day t close
        if pending_target_w is not None and pending_target_spy is not None:
            target_w = np.where(alive_t, pending_target_w, 0.0)
            target_sum = float(np.sum(target_w))
            if (not use_optimizer) and target_sum > 1e-9:
                target_w = target_w / target_sum
            target_spy = pending_target_spy if target_sum > 1e-9 else 0.0

            dw = target_w - w_pre
            # Suppress tiny drift-rebalancing orders on already-held positions; always execute
            # full entries (w_pre == 0) and full exits (target_w == 0).
            is_drift_only = (w_pre > 1e-9) & (target_w > 1e-9) & (np.abs(dw) < min_rebalance_dw)
            target_w = np.where(is_drift_only, w_pre, target_w)
            dw = target_w - w_pre

            trade_usd = np.abs(dw) * equity_gross
            traded = (trade_usd > 1e-6) & alive_t

            if np.any(traded):
                shares = trade_usd[traded] / px_t[traded]
                comm_t += float(np.sum(np.maximum(0.35, 0.0035 * shares)))

                adv_safe = np.where(
                    np.isfinite(adv_t[traded]) & (adv_t[traded] > 1e4),
                    adv_t[traded],
                    1e5,
                )
                dv_safe = np.where(np.isfinite(dvol_t[traded]), dvol_t[traded], 0.015)
                participation = trade_usd[traded] / adv_safe
                impact_bps_rate = np.minimum(impact_eta * dv_safe * np.sqrt(participation), 0.05)
                impact_t += float(np.sum(trade_usd[traded] * impact_bps_rate))

            dw_spy = target_spy - w_spy_pre
            if abs(w_spy_pre) > 1e-9 and abs(target_spy) > 1e-9 and abs(dw_spy) < min_rebalance_dw:
                target_spy = w_spy_pre
                dw_spy = 0.0
            spy_trade_usd = abs(dw_spy) * equity_gross
            if spy_trade_usd > 1e-6:
                spy_shares = spy_trade_usd / max(float(spy_px[t]), 1.0)
                comm_t += max(0.35, 0.0035 * spy_shares)
                spy_part = spy_trade_usd / max(float(spy_adv[t]), 1e7)
                spy_imp_rate = min(impact_eta * float(spy_dvol[t]) * math.sqrt(spy_part), 0.02)
                impact_t += spy_trade_usd * spy_imp_rate

            turnover_t += 0.5 * (float(np.sum(np.abs(dw))) + abs(dw_spy))
            w = target_w
            w_spy = target_spy
            pending_target_w = None
            pending_target_spy = None
        else:
            w = w_pre
            w_spy = w_spy_pre

        # 3. Deduct transaction costs and record NAV
        total_cost_t = comm_t + impact_t + h_drag_t
        equity_new = max(equity_gross - total_cost_t, 1e-6)
        net_ret_t = equity_new / equity - 1.0
        cost_ret_t = total_cost_t / equity

        gross_rets[t] = g_ret_t
        net_rets[t] = net_ret_t
        hedge_rets[t] = h_ret_t
        cost_rets[t] = cost_ret_t
        comm_arr[t] = comm_t
        impact_arr[t] = impact_t
        hedge_drag_arr[t] = h_drag_t
        turnover_arr[t] = turnover_t
        equity_arr[t] = equity_new
        equity = equity_new

        # 4. Schedule next rebalance strictly from day t close signals (executes on t+1)
        days_since_rebal += 1
        if days_since_rebal >= rebalance_every:
            scores_t = score_mat[t]
            valid_sig = alive_t & np.isfinite(scores_t)
            n_valid = int(np.sum(valid_sig))
            if n_valid > 0:
                throttle = 1.0
                if exposure_by_date is not None:
                    throttle = float(exposure_by_date.get(dates[t], 1.0))
                    throttle = min(max(throttle, 0.0), 1.0)
                if use_optimizer:
                    next_w, next_spy = _optimizer_target_weights(
                        predictions_df=predictions_df,
                        prices_df=eq_prices,
                        as_of=dates[t],
                        perms=perms,
                        settings=settings or CupelSettings(),
                        spy_prices=resolved_spy,
                    )
                    if next_w is None:
                        days_since_rebal += 0
                    else:
                        pending_target_w = next_w * throttle
                        pending_target_spy = float(next_spy) * throttle
                        days_since_rebal = 0
                else:
                    k = min(top_k, n_valid)
                    valid_idx = np.flatnonzero(valid_sig)
                    # Deterministic descending sort by score (tie-break by permaticker index)
                    order = np.argsort(-scores_t[valid_idx], kind="mergesort")
                    chosen = valid_idx[order[:k]]
                    next_w = np.zeros(n_len, dtype=np.float64)
                    next_w[chosen] = (1.0 / float(k)) * throttle
                    pending_target_w = next_w
                    pending_target_spy = (
                        -float(spy_hedge_beta) * throttle if spy_hedge_beta > 0.0 else 0.0
                    )
                    days_since_rebal = 0

    running_max = np.maximum.accumulate(equity_arr)
    drawdowns = equity_arr / np.maximum(running_max, 1e-9) - 1.0

    # Summary statistics over the active period (starting from first non-zero position/cost day)
    active_mask = (np.abs(net_rets) > 0.0) | (turnover_arr > 0.0)
    first_active = int(np.argmax(active_mask)) if np.any(active_mask) else 0
    r_net = net_rets[first_active:]
    r_gross = gross_rets[first_active:]
    n_active = max(len(r_net), 1)

    cagr = (
        float((equity_arr[-1] / capital_usd) ** (TRADING_DAYS_PER_YEAR / n_active) - 1.0)
        if equity_arr[-1] > 0.0
        else -1.0
    )
    net_std = float(np.std(r_net, ddof=1)) if n_active > 1 else 0.0
    gross_std = float(np.std(r_gross, ddof=1)) if n_active > 1 else 0.0
    ann_vol = net_std * SQRT_252
    net_sharpe = float((np.mean(r_net) / net_std) * SQRT_252) if net_std > 1e-12 else 0.0
    gross_sharpe = float((np.mean(r_gross) / gross_std) * SQRT_252) if gross_std > 1e-12 else 0.0
    max_dd = float(np.min(drawdowns))
    ann_turnover = float(np.mean(turnover_arr[first_active:]) * TRADING_DAYS_PER_YEAR)

    daily_df = pl.DataFrame(
        {
            "date": dates,
            "gross_return": gross_rets,
            "net_return": net_rets,
            "spy_return": spy_ret,
            "hedge_return": hedge_rets,
            "cost_return": cost_rets,
            "commission_usd": comm_arr,
            "impact_usd": impact_arr,
            "hedge_drag_usd": hedge_drag_arr,
            "turnover": turnover_arr,
            "equity": equity_arr,
            "drawdown": drawdowns,
        }
    )

    return BacktestResult(
        daily_results=daily_df,
        daily_returns=net_rets,
        dates=dates,
        cagr=cagr,
        annualized_vol=ann_vol,
        net_sharpe=net_sharpe,
        gross_sharpe=gross_sharpe,
        max_drawdown=max_dd,
        annual_turnover=ann_turnover,
        total_commission_usd=float(np.sum(comm_arr)),
        total_impact_usd=float(np.sum(impact_arr)),
        total_hedge_drag_usd=float(np.sum(hedge_drag_arr)),
        final_equity=float(equity_arr[-1]),
    )

"""Execution reconciler & Hard Gate 2 Paper-vs-Backtest Slippage Parity gate (Phase 2)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cupel.execution.broker import BrokerAdapter
from cupel.portfolio.optimizer import apply_no_trade_bands
from cupel.portfolio.risk import KillSwitchLevel, RiskSupervisor
from cupel.schemas import (
    HEDGE_TICKER,
    FillRecord,
    GateCheckResult,
    OrderIntent,
    PortfolioWeight,
    RiskCheckResult,
)

_EPS = 1e-9


class RebalanceResult(BaseModel):
    """End-to-end rebalance cycle output returned by `ExecutionReconciler.rebalance`."""

    model_config = ConfigDict(extra="forbid")

    risk_check: RiskCheckResult
    effective_weights: list[PortfolioWeight] = Field(default_factory=list)
    orders: list[OrderIntent] = Field(default_factory=list)
    fills: list[FillRecord] = Field(default_factory=list)
    nav_before: float = Field(gt=0.0)
    nav_after: float = Field(gt=0.0)
    total_commission_usd: float = Field(default=0.0, ge=0.0)
    total_notional_traded_usd: float = Field(default=0.0, ge=0.0)


class ExecutionReconciler:
    """Reconciles target portfolio weights into risk-checked broker orders and fills."""

    def __init__(
        self,
        broker: BrokerAdapter,
        risk_supervisor: RiskSupervisor,
        *,
        band_bps: float = 50.0,
        min_notional_usd: float = 100.0,
        limit_collar_bps: float = 50.0,
        default_order_type: Literal["market", "limit", "moc", "vwap"] = "limit",
        broker_name: str = "ibkr",
    ) -> None:
        if band_bps < 0.0:
            raise ValueError(f"band_bps must be >= 0, got {band_bps}")
        if min_notional_usd < 0.0:
            raise ValueError(f"min_notional_usd must be >= 0, got {min_notional_usd}")
        if limit_collar_bps < 0.0:
            raise ValueError(f"limit_collar_bps must be >= 0, got {limit_collar_bps}")

        self.broker = broker
        self.risk_supervisor = risk_supervisor
        self.band_bps = float(band_bps)
        self.min_notional_usd = float(min_notional_usd)
        self.limit_collar_bps = float(limit_collar_bps)
        self.default_order_type = default_order_type
        self.broker_name = broker_name

    def build_order_intents(
        self,
        target_weights: Sequence[PortfolioWeight],
        current_positions: Mapping[str, float],
        nav: float,
        live_prices: Mapping[str, float],
        *,
        rebalance_date: date | None = None,
        permaticker_map: Mapping[str, int] | None = None,
        apply_bands: bool = True,
    ) -> list[OrderIntent]:
        """Convert target weights + current positions + NAV + live prices into `OrderIntent`s.

        Applies the no-trade band filter and minimum notional threshold (`min_notional_usd`)
        to prevent IBKR Pro $0.35 minimum commission drag on tiny rebalances. Full exits and
        emergency flatten orders bypass the band and notional floor.
        """
        if nav <= 0.0:
            raise ValueError(f"nav must be > 0, got {nav}")

        as_of = (
            rebalance_date
            or (target_weights[0].date if target_weights else datetime.now(UTC).date())
        )

        current_weights: dict[str, float] = {}
        for ticker, shares in current_positions.items():
            if abs(shares) <= _EPS:
                continue
            px = live_prices.get(ticker)
            if px is None or px <= 0.0:
                raise KeyError(f"Missing positive live price for held position {ticker!r}")
            current_weights[ticker] = (float(shares) * float(px)) / float(nav)

        is_full_flatten = len(target_weights) > 0 and all(
            abs(w.target_weight) <= _EPS for w in target_weights
        )

        if apply_bands and self.band_bps > 0.0 and not is_full_flatten:
            effective_targets = apply_no_trade_bands(
                current_weights,
                target_weights,
                band_bps=self.band_bps,
            )
        else:
            effective_targets = list(target_weights)

        target_by_ticker: dict[str, PortfolioWeight] = {w.ticker: w for w in effective_targets}
        all_tickers = sorted(set(target_by_ticker.keys()) | set(current_weights.keys()))

        intents: list[OrderIntent] = []
        for ticker in all_tickers:
            curr_shares = float(current_positions.get(ticker, 0.0))
            tgt_obj = target_by_ticker.get(ticker)
            tgt_w = tgt_obj.target_weight if tgt_obj is not None else 0.0

            if abs(curr_shares) <= _EPS and abs(tgt_w) <= _EPS:
                continue

            px = live_prices.get(ticker)
            if px is None or px <= 0.0:
                raise KeyError(f"Missing positive live price for ticker {ticker!r}")
            px_f = float(px)

            tgt_shares = (tgt_w * float(nav)) / px_f
            delta_shares = tgt_shares - curr_shares
            if abs(delta_shares) < 1e-6:
                continue

            notional = abs(delta_shares) * px_f
            is_exit = abs(tgt_w) <= _EPS

            # Skip tiny rebalances below min_notional_usd to eliminate $0.35 fee drag;
            # full exits / emergency flattens always execute unless sub-$1 dust.
            if not is_exit and notional < self.min_notional_usd:
                continue
            if is_exit and notional < 1.0:
                continue

            side: Literal["buy", "sell"] = "buy" if delta_shares > 0.0 else "sell"
            limit_price: float | None = None
            if self.default_order_type == "limit":
                mult = (
                    1.0 + self.limit_collar_bps / 10_000.0
                    if side == "buy"
                    else 1.0 - self.limit_collar_bps / 10_000.0
                )
                limit_price = round(max(px_f * mult, 1e-4), 4)

            perm = (
                tgt_obj.permaticker
                if tgt_obj is not None
                else int((permaticker_map or {}).get(ticker, 0))
            )
            is_hedge = (
                tgt_obj.is_hedge if tgt_obj is not None else (ticker.upper() == HEDGE_TICKER)
            )
            reason = "flatten" if is_full_flatten else ("exit" if is_exit else "rebalance")

            intents.append(
                OrderIntent(
                    order_id=f"ord-{as_of.isoformat()}-{ticker}-{uuid.uuid4().hex[:8]}",
                    date=as_of,
                    permaticker=perm,
                    ticker=ticker,
                    side=side,
                    quantity=round(abs(delta_shares), 6),
                    target_weight=round(tgt_w, 6),
                    order_type=self.default_order_type,
                    limit_price=limit_price,
                    is_hedge=is_hedge,
                    broker=self.broker_name,
                    reason=reason,
                )
            )

        # Execute sells before buys to release cash/margin before opening new exposure
        intents.sort(key=lambda o: (0 if o.side == "sell" else 1, o.ticker))
        return intents

    def rebalance(
        self,
        target_weights: Sequence[PortfolioWeight],
        live_prices: Mapping[str, float],
        *,
        sector_map: Mapping[str, str] | Mapping[int, str] | None = None,
        daily_pnl_pct: float | None = None,
        start_of_day_nav: float | None = None,
        rebalance_date: date | None = None,
        permaticker_map: Mapping[str, int] | None = None,
        auto_apply_kill_switch: bool = True,
    ) -> RebalanceResult:
        """Execute a full risk-gated rebalance cycle through `RiskSupervisor` & `BrokerAdapter`."""
        nav_before = self.broker.get_account_nav()
        current_positions = self.broker.get_positions()
        if start_of_day_nav is None and daily_pnl_pct is None:
            start_of_day_nav = float(self.risk_supervisor.last_nav)

        current_weights: dict[str, float] = {}
        for ticker, shares in current_positions.items():
            if abs(shares) <= _EPS:
                continue
            px = live_prices.get(ticker)
            if px is not None and px > 0.0:
                current_weights[ticker] = (float(shares) * float(px)) / float(nav_before)

        self.risk_supervisor.update_portfolio_state(
            nav_before,
            daily_pnl_pct=daily_pnl_pct,
            start_of_day_nav=start_of_day_nav,
        )

        if auto_apply_kill_switch and self.risk_supervisor.level != KillSwitchLevel.NORMAL:
            effective_weights = self.risk_supervisor.apply_kill_switch(
                target_weights,
                current_weights=current_weights,
                permaticker_map=permaticker_map,
                as_of_date=rebalance_date,
            )
        else:
            effective_weights = list(target_weights)

        risk_check = self.risk_supervisor.check_pre_trade(
            effective_weights,
            sector_map=sector_map,
            current_weights=current_weights,
        )

        if not risk_check.approved:
            return RebalanceResult(
                risk_check=risk_check,
                effective_weights=effective_weights,
                orders=[],
                fills=[],
                nav_before=nav_before,
                nav_after=nav_before,
                total_commission_usd=0.0,
                total_notional_traded_usd=0.0,
            )

        is_hard_flatten = self.risk_supervisor.level == KillSwitchLevel.HARD_FLATTEN
        orders = self.build_order_intents(
            effective_weights,
            current_positions,
            nav_before,
            live_prices,
            rebalance_date=rebalance_date,
            permaticker_map=permaticker_map,
            apply_bands=not is_hard_flatten,
        )

        fills = self.broker.submit_orders(orders) if orders else []
        nav_after = self.broker.get_account_nav()

        total_comm = round(sum(f.commission_usd for f in fills), 6)
        total_notional = round(
            sum(f.quantity * f.fill_price for f in fills if f.status in ("filled", "partial")),
            6,
        )

        return RebalanceResult(
            risk_check=risk_check,
            effective_weights=effective_weights,
            orders=orders,
            fills=fills,
            nav_before=nav_before,
            nav_after=nav_after,
            total_commission_usd=total_comm,
            total_notional_traded_usd=total_notional,
        )


def evaluate_hard_gate_2(
    paper_fills: Sequence[FillRecord],
    expected_slippage_bps: float | Mapping[str, float],
    *,
    tolerance_pct: float = 0.15,
) -> GateCheckResult:
    """Evaluate Hard Gate 2: Paper-vs-Backtest Slippage Parity.

    Passes when the notional-weighted realized paper slippage (in bps) stays within
    `+-tolerance_pct` (default 15%) of backtest expected slippage.
    """
    if tolerance_pct < 0.0:
        raise ValueError(f"tolerance_pct must be >= 0, got {tolerance_pct}")

    executed = [f for f in paper_fills if f.status in ("filled", "partial") and f.quantity > 0.0]
    if not executed:
        return GateCheckResult(
            gate_name="hard_gate_2_slippage_parity",
            passed=False,
            metrics={"fill_count": 0.0},
            thresholds={"tolerance_pct": float(tolerance_pct)},
            details="No executed paper fills provided for Hard Gate 2 evaluation.",
        )

    total_notional = 0.0
    weighted_realized = 0.0
    weighted_expected = 0.0
    total_commission = 0.0

    for fill in executed:
        notional = float(fill.quantity) * float(fill.fill_price)
        if isinstance(expected_slippage_bps, Mapping):
            exp_bps = float(
                expected_slippage_bps.get(
                    fill.ticker,
                    expected_slippage_bps.get(fill.order_id, 0.0),
                )
            )
        else:
            exp_bps = float(expected_slippage_bps)

        total_notional += notional
        weighted_realized += notional * float(fill.slippage_bps)
        weighted_expected += notional * exp_bps
        total_commission += float(fill.commission_usd)

    realized_bps = weighted_realized / total_notional if total_notional > 0.0 else 0.0
    expected_bps = weighted_expected / total_notional if total_notional > 0.0 else 0.0
    commission_bps = (total_commission / total_notional) * 10_000.0 if total_notional > 0.0 else 0.0

    if expected_bps > 0.0:
        relative_deviation = abs(realized_bps - expected_bps) / expected_bps
    else:
        relative_deviation = 0.0 if abs(realized_bps) <= _EPS else float("inf")

    passed = relative_deviation <= tolerance_pct + 1e-12
    max_allowed = expected_bps * (1.0 + tolerance_pct)
    min_allowed = expected_bps * max(0.0, 1.0 - tolerance_pct)

    details = (
        f"Realized paper slippage={realized_bps:.3f} bps vs expected={expected_bps:.3f} bps "
        f"(rel_dev={relative_deviation:.2%}, tolerance={tolerance_pct:.2%}); "
        f"commission={commission_bps:.2f} bps across {len(executed)} fills."
    )

    return GateCheckResult(
        gate_name="hard_gate_2_slippage_parity",
        passed=passed,
        metrics={
            "fill_count": float(len(executed)),
            "realized_slippage_bps": round(realized_bps, 6),
            "expected_slippage_bps": round(expected_bps, 6),
            "relative_deviation_pct": round(relative_deviation, 6),
            "total_notional_usd": round(total_notional, 4),
            "total_commission_usd": round(total_commission, 6),
            "commission_bps": round(commission_bps, 6),
        },
        thresholds={
            "tolerance_pct": float(tolerance_pct),
            "min_allowed_slippage_bps": round(min_allowed, 6),
            "max_allowed_slippage_bps": round(max_allowed, 6),
        },
        details=details,
    )

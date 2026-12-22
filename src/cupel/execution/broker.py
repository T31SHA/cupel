"""Broker abstraction, IBKR Pro Tiered commission math, and deterministic PaperBrokerAdapter."""

from __future__ import annotations

import math
import sqlite3
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from cupel.schemas import HEDGE_TICKER, FillRecord, OrderIntent

IBKR_PRO_MIN_COMMISSION_USD = 0.35
IBKR_PRO_PER_SHARE_USD = 0.0035


def ibkr_pro_tiered_commission(
    shares: float,
    *,
    min_usd: float = IBKR_PRO_MIN_COMMISSION_USD,
    per_share_usd: float = IBKR_PRO_PER_SHARE_USD,
) -> float:
    """Compute IBKR Pro Tiered US equity commission: `max($0.35, $0.0035 * shares)`."""
    qty = abs(float(shares))
    if qty <= 0.0:
        return 0.0
    return round(max(float(min_usd), float(per_share_usd) * qty), 6)


class BrokerAdapter(ABC):
    """Broker-agnostic execution interface implemented by paper and IBKR Pro adapters."""

    @abstractmethod
    def connect(self) -> None:
        """Establish a broker session."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the broker session cleanly."""

    @abstractmethod
    def get_account_nav(self) -> float:
        """Return current net liquidation value (NAV) in USD."""

    @abstractmethod
    def get_positions(self) -> dict[str, float]:
        """Return current signed share positions keyed by ticker (`+` long, `-` short)."""

    @abstractmethod
    def submit_orders(self, orders: Sequence[OrderIntent]) -> list[FillRecord]:
        """Submit order intents and return normalized execution fill records."""

    @abstractmethod
    def cancel_all(self) -> int:
        """Cancel all active open orders and return the number cancelled."""


class PaperBrokerAdapter(BrokerAdapter):
    """Deterministic paper broker with fractional shares, IBKR Pro fees, and SQLite fill ledger.

    Slippage model (deterministic, adverse bps):
        `slippage_bps = half_spread_bps + impact_coeff_bps * sqrt(quantity / adv_shares)`
    """

    def __init__(
        self,
        *,
        initial_cash: float = 20_000.0,
        ledger_path: Path | str | None = None,
        market_prices: Mapping[str, float] | None = None,
        adv_shares: Mapping[str, float] | None = None,
        half_spread_bps: float = 2.0,
        spy_half_spread_bps: float = 0.5,
        impact_coeff_bps: float = 10.0,
        default_adv_shares: float = 2_000_000.0,
        spy_adv_shares: float = 65_000_000.0,
        broker_name: str = "paper_ibkr",
    ) -> None:
        if initial_cash <= 0.0:
            raise ValueError(f"initial_cash must be > 0, got {initial_cash}")
        self._cash: float = float(initial_cash)
        self._positions: dict[str, float] = {}
        self._market_prices: dict[str, float] = {
            str(k): float(v) for k, v in (market_prices or {}).items()
        }
        self._adv_shares: dict[str, float] = {
            str(k): float(v) for k, v in (adv_shares or {}).items()
        }
        self.half_spread_bps = float(half_spread_bps)
        self.spy_half_spread_bps = float(spy_half_spread_bps)
        self.impact_coeff_bps = float(impact_coeff_bps)
        self.default_adv_shares = float(default_adv_shares)
        self.spy_adv_shares = float(spy_adv_shares)
        self.broker_name = broker_name

        self._connected: bool = False
        self._open_orders: list[OrderIntent] = []

        self._ledger_path: Path | None = Path(ledger_path) if ledger_path is not None else None
        if self._ledger_path is not None:
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self._ledger_path)
        else:
            self._conn = sqlite3.connect(":memory:")
        self._init_ledger()
        self._restore_from_ledger(initial_cash)

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def cash_usd(self) -> float:
        return self._cash

    @property
    def ledger_path(self) -> Path | None:
        return self._ledger_path

    def _init_ledger(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fills (
                fill_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                filled_at TEXT NOT NULL,
                permaticker INTEGER NOT NULL,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity REAL NOT NULL,
                fill_price REAL NOT NULL,
                commission_usd REAL NOT NULL,
                slippage_bps REAL NOT NULL,
                broker TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO ledger_meta (key, value) VALUES ('initial_cash', ?)",
            (str(self._cash),),
        )
        self._conn.commit()

    def _restore_from_ledger(self, initial_cash: float) -> None:
        """Rebuild cash and positions by replaying persisted fills."""
        row = self._conn.execute(
            "SELECT value FROM ledger_meta WHERE key = 'initial_cash'"
        ).fetchone()
        cash = float(row[0]) if row is not None else float(initial_cash)
        positions: dict[str, float] = {}
        for fill in self.get_fill_history():
            if fill.status not in ("filled", "partial") or fill.quantity <= 0.0:
                continue
            signed = fill.quantity if fill.side == "buy" else -fill.quantity
            new_qty = positions.get(fill.ticker, 0.0) + signed
            if abs(new_qty) < 1e-9:
                positions.pop(fill.ticker, None)
            else:
                positions[fill.ticker] = round(new_qty, 8)
            if fill.side == "buy":
                cash -= fill.quantity * fill.fill_price + fill.commission_usd
            else:
                cash += fill.quantity * fill.fill_price - fill.commission_usd
        self._cash = float(cash)
        self._positions = positions

    def set_market_prices(
        self,
        prices: Mapping[str, float],
        *,
        adv_shares: Mapping[str, float] | None = None,
    ) -> None:
        """Update mark-to-market reference prices and optional ADV volumes."""
        for ticker, px in prices.items():
            px_f = float(px)
            if px_f <= 0.0:
                raise ValueError(f"Price for {ticker} must be > 0, got {px_f}")
            self._market_prices[str(ticker)] = px_f
        if adv_shares is not None:
            for ticker, adv in adv_shares.items():
                adv_f = float(adv)
                if adv_f <= 0.0:
                    raise ValueError(f"ADV for {ticker} must be > 0, got {adv_f}")
                self._adv_shares[str(ticker)] = adv_f

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connected = False
        self._conn.close()

    def get_account_nav(self) -> float:
        equity_val = 0.0
        for ticker, qty in self._positions.items():
            px = self._market_prices.get(ticker)
            if px is None:
                raise KeyError(f"Missing mark-to-market price for held position {ticker!r}")
            equity_val += qty * px
        return round(self._cash + equity_val, 6)

    def get_positions(self) -> dict[str, float]:
        return {k: v for k, v in self._positions.items() if abs(v) > 1e-9}

    def estimate_slippage_bps(self, ticker: str, quantity: float) -> float:
        """Deterministic half-spread + square-root market impact slippage in bps."""
        is_spy = ticker.upper() == HEDGE_TICKER
        half_spread = self.spy_half_spread_bps if is_spy else self.half_spread_bps
        adv = self._adv_shares.get(
            ticker,
            self.spy_adv_shares if is_spy else self.default_adv_shares,
        )
        participation = max(abs(float(quantity)), 0.0) / max(adv, 1.0)
        return round(half_spread + self.impact_coeff_bps * math.sqrt(participation), 6)

    def submit_orders(self, orders: Sequence[OrderIntent]) -> list[FillRecord]:
        fills: list[FillRecord] = []
        now = datetime.now(UTC)

        for order in orders:
            ref_price = self._market_prices.get(order.ticker)
            if ref_price is None and order.limit_price is not None:
                ref_price = float(order.limit_price)
                self._market_prices[order.ticker] = ref_price

            if ref_price is None or ref_price <= 0.0:
                fill = FillRecord(
                    fill_id=f"fill-{uuid.uuid4().hex[:12]}",
                    order_id=order.order_id,
                    filled_at=now,
                    permaticker=order.permaticker,
                    ticker=order.ticker,
                    side=order.side,
                    quantity=0.0,
                    fill_price=1.0,
                    commission_usd=0.0,
                    slippage_bps=0.0,
                    broker=self.broker_name,
                    status="rejected",
                )
                self._record_fill(fill)
                fills.append(fill)
                continue

            slip_bps = self.estimate_slippage_bps(order.ticker, order.quantity)
            if order.side == "buy":
                exec_price = ref_price * (1.0 + slip_bps / 10_000.0)
            else:
                exec_price = ref_price * (1.0 - slip_bps / 10_000.0)
            exec_price = round(max(exec_price, 1e-6), 6)

            # Enforce limit order price protection
            limit_rejected = False
            if order.order_type == "limit" and order.limit_price is not None:
                if order.side == "buy" and exec_price > order.limit_price:
                    limit_rejected = True
                elif order.side == "sell" and exec_price < order.limit_price:
                    limit_rejected = True

            if limit_rejected:
                fill = FillRecord(
                    fill_id=f"fill-{uuid.uuid4().hex[:12]}",
                    order_id=order.order_id,
                    filled_at=now,
                    permaticker=order.permaticker,
                    ticker=order.ticker,
                    side=order.side,
                    quantity=0.0,
                    fill_price=ref_price,
                    commission_usd=0.0,
                    slippage_bps=0.0,
                    broker=self.broker_name,
                    status="rejected",
                )
                self._record_fill(fill)
                fills.append(fill)
                continue

            commission = ibkr_pro_tiered_commission(order.quantity)
            signed_qty = order.quantity if order.side == "buy" else -order.quantity
            new_qty = self._positions.get(order.ticker, 0.0) + signed_qty
            if abs(new_qty) < 1e-9:
                self._positions.pop(order.ticker, None)
            else:
                self._positions[order.ticker] = round(new_qty, 8)

            if order.side == "buy":
                self._cash -= order.quantity * exec_price + commission
            else:
                self._cash += order.quantity * exec_price - commission

            fill = FillRecord(
                fill_id=f"fill-{uuid.uuid4().hex[:12]}",
                order_id=order.order_id,
                filled_at=now,
                permaticker=order.permaticker,
                ticker=order.ticker,
                side=order.side,
                quantity=round(order.quantity, 8),
                fill_price=exec_price,
                commission_usd=commission,
                slippage_bps=slip_bps,
                broker=self.broker_name,
                status="filled",
            )
            self._record_fill(fill)
            fills.append(fill)

        return fills

    def cancel_all(self) -> int:
        count = len(self._open_orders)
        self._open_orders.clear()
        return count

    def _record_fill(self, fill: FillRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO fills (
                fill_id, order_id, filled_at, permaticker, ticker, side,
                quantity, fill_price, commission_usd, slippage_bps, broker, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.fill_id,
                fill.order_id,
                fill.filled_at.isoformat(),
                fill.permaticker,
                fill.ticker,
                fill.side,
                fill.quantity,
                fill.fill_price,
                fill.commission_usd,
                fill.slippage_bps,
                fill.broker,
                fill.status,
            ),
        )
        self._conn.commit()

    def get_fill_history(self) -> list[FillRecord]:
        """Read all persisted fills from the SQLite ledger in insertion order."""
        rows = self._conn.execute(
            """
            SELECT fill_id, order_id, filled_at, permaticker, ticker, side,
                   quantity, fill_price, commission_usd, slippage_bps, broker, status
            FROM fills ORDER BY rowid ASC
            """
        ).fetchall()
        return [
            FillRecord(
                fill_id=r[0],
                order_id=r[1],
                filled_at=datetime.fromisoformat(r[2]),
                permaticker=int(r[3]),
                ticker=r[4],
                side=r[5],
                quantity=float(r[6]),
                fill_price=float(r[7]),
                commission_usd=float(r[8]),
                slippage_bps=float(r[9]),
                broker=r[10],
                status=r[11],
            )
            for r in rows
        ]

"""Production-ready IBKR Pro adapter built on lazy-imported `ib_async`.

Supports TWS / IB Gateway configuration, paper (`port=4002`) vs live (`port=4001`) parity
mode, fractional equity orders, IBKR Adaptive limit order construction, and reconnect watchdog.
Safe to import and instantiate even when optional `ib-async` extra is not installed.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cupel.execution.broker import BrokerAdapter, ibkr_pro_tiered_commission
from cupel.schemas import FillRecord, OrderIntent

logger = logging.getLogger(__name__)

IBKR_GATEWAY_LIVE_PORT = 4001
IBKR_GATEWAY_PAPER_PORT = 4002
IBKR_TWS_LIVE_PORT = 7496
IBKR_TWS_PAPER_PORT = 7497


class IBKRConfig(BaseModel):
    """Connection and execution settings for Interactive Brokers TWS / IB Gateway."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["paper", "live"] = "paper"
    host: str = "127.0.0.1"
    port: int | None = Field(
        default=None,
        description="Defaults to 4002 (IB Gateway paper) or 4001 (IB Gateway live).",
    )
    client_id: int = Field(default=1, ge=0)
    readonly: bool = False
    timeout_sec: float = Field(default=15.0, gt=0.0)
    max_reconnect_attempts: int = Field(default=5, ge=1)
    reconnect_backoff_sec: float = Field(default=2.0, ge=0.0)
    use_adaptive_algo: bool = True
    adaptive_priority: Literal["Patient", "Normal", "Urgent"] = "Normal"
    exchange: str = "SMART"
    currency: str = "USD"
    fill_wait_sec: float = Field(default=5.0, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _load_env_endpoint(cls, data: object) -> object:
        """Load `IBKR_HOST` / `IBKR_PORT` when the caller did not pass them explicitly."""
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "host" not in merged:
            host = os.environ.get("IBKR_HOST") or os.environ.get("CUPEL_IBKR_HOST")
            if host:
                merged["host"] = host
        if "port" not in merged:
            raw_port = os.environ.get("IBKR_PORT") or os.environ.get("CUPEL_IBKR_PORT")
            if raw_port:
                merged["port"] = int(raw_port)
        return merged

    @property
    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        return IBKR_GATEWAY_PAPER_PORT if self.mode == "paper" else IBKR_GATEWAY_LIVE_PORT

    @property
    def broker_label(self) -> str:
        return f"ibkr_{self.mode}"


def _import_ib_async() -> Any:
    """Lazy-import `ib_async` only when live/paper gateway I/O is invoked."""
    try:
        return importlib.import_module("ib_async")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The optional 'ib_async' dependency is required for IBKRProAdapter connectivity. "
            "Install it with `uv sync --extra broker` or `pip install cupel[broker]`."
        ) from exc


class IBKRProAdapter(BrokerAdapter):
    """IBKR Pro execution adapter with paper/live parity and reconnect watchdog."""

    def __init__(
        self,
        config: IBKRConfig | None = None,
        *,
        mode: Literal["paper", "live"] | None = None,
        host: str | None = None,
        port: int | None = None,
        client_id: int | None = None,
        ib_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            kwargs: dict[str, Any] = {}
            if mode is not None:
                kwargs["mode"] = mode
            if host is not None:
                kwargs["host"] = host
            if port is not None:
                kwargs["port"] = port
            if client_id is not None:
                kwargs["client_id"] = client_id
            self.config = IBKRConfig(**kwargs)

        self._ib: Any | None = ib_client
        self._sleep = sleep_fn
        self._disconnect_events: int = 0
        self._watchdog_attached: bool = False

    @property
    def port(self) -> int:
        return self.config.resolved_port

    @property
    def is_connected(self) -> bool:
        return bool(self._ib is not None and self._ib.isConnected())

    # ------------------------------------------------------------------
    # Pure Contract & Order Spec Builders (usable without ib_async)
    # ------------------------------------------------------------------

    def build_contract_spec(self, ticker: str) -> dict[str, str]:
        """Return canonical US equity contract parameters for IBKR SMART routing."""
        return {
            "symbol": ticker.upper(),
            "secType": "STK",
            "exchange": self.config.exchange,
            "currency": self.config.currency,
        }

    def build_order_spec(self, intent: OrderIntent) -> dict[str, Any]:
        """Translate a frozen `OrderIntent` into an IBKR order specification dict.

        Supports fractional share quantities and IBKR Adaptive algo limit orders with
        identical behavior across paper (`port=4002`) and live (`port=4001`) parity modes.
        """
        action = "BUY" if intent.side == "buy" else "SELL"
        qty = round(float(intent.quantity), 4)
        is_fractional = abs(qty - round(qty)) > 1e-6

        spec: dict[str, Any] = {
            "action": action,
            "totalQuantity": qty,
            "isFractional": is_fractional,
            "tif": "DAY",
            "outsideRth": False,
            "orderRef": intent.order_id,
            "mode": self.config.mode,
            "port": self.config.resolved_port,
        }

        if intent.order_type == "limit" and intent.limit_price is not None:
            spec["orderType"] = "LMT"
            spec["lmtPrice"] = round(float(intent.limit_price), 4)
            # IBKR Adaptive algo applies to whole-share SMART limit orders; fractional
            # orders route directly on SMART as standard LMT/MKT.
            if self.config.use_adaptive_algo and not is_fractional:
                spec["algoStrategy"] = "Adaptive"
                spec["algoParams"] = {"adaptivePriority": self.config.adaptive_priority}
        elif intent.order_type == "moc":
            spec["orderType"] = "MOC"
        elif intent.order_type == "vwap":
            spec["orderType"] = "MKT"
            if not is_fractional:
                spec["algoStrategy"] = "Vwap"
        else:
            spec["orderType"] = "MKT"

        return spec

    # ------------------------------------------------------------------
    # Connection & Reconnect Watchdog
    # ------------------------------------------------------------------

    def _on_disconnected(self) -> None:
        self._disconnect_events += 1
        logger.warning(
            "IBKR gateway disconnected (mode=%s, host=%s, port=%d, events=%d).",
            self.config.mode,
            self.config.host,
            self.config.resolved_port,
            self._disconnect_events,
        )

    def connect(self) -> None:
        if self._ib is None:
            ib_mod = _import_ib_async()
            self._ib = ib_mod.IB()

        if self._ib.isConnected():
            return

        self._ib.connect(
            self.config.host,
            self.config.resolved_port,
            clientId=self.config.client_id,
            timeout=self.config.timeout_sec,
            readonly=self.config.readonly,
        )
        if not self._watchdog_attached and hasattr(self._ib, "disconnectedEvent"):
            self._ib.disconnectedEvent += self._on_disconnected
            self._watchdog_attached = True

    def ensure_connected(self) -> None:
        """Reconnect watchdog with bounded linear/exponential backoff."""
        if self.is_connected:
            return

        last_exc: Exception | None = None
        for attempt in range(1, self.config.max_reconnect_attempts + 1):
            try:
                self.connect()
                if self.is_connected:
                    return
            except Exception as exc:  # pragma: no cover - defensive runtime path
                last_exc = exc
                logger.warning(
                    "IBKR reconnect attempt %d/%d failed: %s",
                    attempt,
                    self.config.max_reconnect_attempts,
                    exc,
                )
            if attempt < self.config.max_reconnect_attempts:
                delay = self.config.reconnect_backoff_sec * (2 ** (attempt - 1))
                if delay > 0.0:
                    self._sleep(delay)

        raise ConnectionError(
            f"Unable to connect to IBKR ({self.config.host}:{self.config.resolved_port}) "
            f"after {self.config.max_reconnect_attempts} attempts."
        ) from last_exc

    def disconnect(self) -> None:
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()

    # ------------------------------------------------------------------
    # Account Queries & Order Submission
    # ------------------------------------------------------------------

    def get_account_nav(self) -> float:
        self.ensure_connected()
        assert self._ib is not None
        summary = self._ib.accountSummary()
        for item in summary:
            if getattr(item, "tag", None) == "NetLiquidation" and getattr(
                item, "currency", self.config.currency
            ) in (self.config.currency, "BASE", ""):
                return float(item.value)
        raise RuntimeError("NetLiquidation not found in IBKR account summary.")

    def get_positions(self) -> dict[str, float]:
        self.ensure_connected()
        assert self._ib is not None
        positions: dict[str, float] = {}
        for pos in self._ib.positions():
            symbol = str(pos.contract.symbol).upper()
            qty = float(pos.position)
            if abs(qty) > 1e-9:
                positions[symbol] = positions.get(symbol, 0.0) + qty
        return positions

    def _to_ib_contract(self, ib_mod: Any, ticker: str) -> Any:
        spec = self.build_contract_spec(ticker)
        return ib_mod.Stock(spec["symbol"], spec["exchange"], spec["currency"])

    def _to_ib_order(self, ib_mod: Any, intent: OrderIntent) -> Any:
        spec = self.build_order_spec(intent)
        order_type = spec["orderType"]
        if order_type == "LMT":
            order = ib_mod.LimitOrder(spec["action"], spec["totalQuantity"], spec["lmtPrice"])
        elif order_type == "MOC":
            order = ib_mod.Order(
                action=spec["action"],
                totalQuantity=spec["totalQuantity"],
                orderType="MOC",
            )
        else:
            order = ib_mod.MarketOrder(spec["action"], spec["totalQuantity"])

        order.tif = spec["tif"]
        order.outsideRth = spec["outsideRth"]
        order.orderRef = spec["orderRef"]

        if "algoStrategy" in spec:
            order.algoStrategy = spec["algoStrategy"]
            if "algoParams" in spec:
                order.algoParams = [
                    ib_mod.TagValue(k, str(v)) for k, v in spec["algoParams"].items()
                ]
        return order

    def submit_orders(self, orders: Sequence[OrderIntent]) -> list[FillRecord]:
        if not orders:
            return []
        self.ensure_connected()
        assert self._ib is not None
        ib_mod = _import_ib_async()

        trades: list[tuple[OrderIntent, Any]] = []
        for intent in orders:
            contract = self._to_ib_contract(ib_mod, intent.ticker)
            qualified = self._ib.qualifyContracts(contract)
            target_contract = qualified[0] if qualified else contract
            ib_order = self._to_ib_order(ib_mod, intent)
            trade = self._ib.placeOrder(target_contract, ib_order)
            trades.append((intent, trade))

        if self.config.fill_wait_sec > 0.0 and hasattr(self._ib, "sleep"):
            self._ib.sleep(self.config.fill_wait_sec)

        now = datetime.now(UTC)
        fills: list[FillRecord] = []
        for intent, trade in trades:
            status_obj = getattr(trade, "orderStatus", None)
            filled_qty = float(getattr(status_obj, "filled", 0.0) or 0.0)
            avg_px = float(getattr(status_obj, "avgFillPrice", 0.0) or 0.0)
            raw_status = str(getattr(status_obj, "status", "")).lower()

            if filled_qty >= intent.quantity - 1e-6 and filled_qty > 0.0:
                norm_status: Literal["filled", "partial", "rejected", "cancelled"] = "filled"
            elif filled_qty > 0.0:
                norm_status = "partial"
            elif "cancel" in raw_status:
                norm_status = "cancelled"
            else:
                norm_status = "rejected"

            # Extract commission from IBKR commission reports if present
            comm_usd = 0.0
            for fill_obj in getattr(trade, "fills", []) or []:
                report = getattr(fill_obj, "commissionReport", None)
                if report is not None and getattr(report, "commission", None) is not None:
                    comm_usd += float(report.commission)
            if comm_usd <= 0.0 and filled_qty > 0.0:
                comm_usd = ibkr_pro_tiered_commission(filled_qty)

            ref_px = intent.limit_price or avg_px or 1.0
            fill_px = avg_px if avg_px > 0.0 else ref_px
            if ref_px > 0.0 and filled_qty > 0.0:
                raw_diff = (fill_px - ref_px) / ref_px
                slip_bps = (raw_diff if intent.side == "buy" else -raw_diff) * 10_000.0
            else:
                slip_bps = 0.0

            fills.append(
                FillRecord(
                    fill_id=f"ibkr-{uuid.uuid4().hex[:12]}",
                    order_id=intent.order_id,
                    filled_at=now,
                    permaticker=intent.permaticker,
                    ticker=intent.ticker,
                    side=intent.side,
                    quantity=round(filled_qty, 8),
                    fill_price=round(max(fill_px, 1e-6), 6),
                    commission_usd=round(max(comm_usd, 0.0), 6),
                    slippage_bps=round(slip_bps, 6),
                    broker=self.config.broker_label,
                    status=norm_status,
                )
            )
        return fills

    def cancel_all(self) -> int:
        self.ensure_connected()
        assert self._ib is not None
        open_trades = list(self._ib.openTrades()) if hasattr(self._ib, "openTrades") else []
        self._ib.reqGlobalCancel()
        return len(open_trades)

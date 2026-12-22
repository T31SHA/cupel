"""Independent Pre-Trade Risk & Kill-Switch Supervisor (Phase 2).

Enforces Stage 1 mandate risk limits and crash-durable kill-switch escalation:
- NORMAL (0): standard operation
- DAILY_HALT (1): daily PnL <= -2% -> freeze new entries / halt new risk
- SOFT_DERISK (2): drawdown <= -8% from high-water mark -> scale all target weights by 50%
- HARD_FLATTEN (3): drawdown <= -12% from high-water mark -> immediate flatten to 0.0

State and high-water mark persist atomically to SQLite (or JSON if `.json` suffix) so
process restarts can NEVER clear an active kill switch without explicit operator reset.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

from cupel.config import CupelSettings
from cupel.schemas import HEDGE_TICKER, PortfolioWeight, RiskCheckResult

_EPS = 1e-6

KillSwitchLiteral = Literal["none", "soft", "hard", "daily_kill"]


class KillSwitchLevel(IntEnum):
    """Monotonically escalating kill-switch severity levels."""

    NORMAL = 0
    DAILY_HALT = 1
    SOFT_DERISK = 2
    HARD_FLATTEN = 3

    def to_schema_literal(self) -> KillSwitchLiteral:
        """Convert enum level into the frozen `RiskCheckResult.kill_switch_level` literal."""
        mapping: dict[KillSwitchLevel, KillSwitchLiteral] = {
            KillSwitchLevel.NORMAL: "none",
            KillSwitchLevel.DAILY_HALT: "daily_kill",
            KillSwitchLevel.SOFT_DERISK: "soft",
            KillSwitchLevel.HARD_FLATTEN: "hard",
        }
        return mapping[self]

    @classmethod
    def from_schema_literal(cls, literal: str) -> KillSwitchLevel:
        mapping = {
            "none": cls.NORMAL,
            "daily_kill": cls.DAILY_HALT,
            "soft": cls.SOFT_DERISK,
            "hard": cls.HARD_FLATTEN,
        }
        if literal not in mapping:
            raise ValueError(f"Unknown kill switch literal: {literal!r}")
        return mapping[literal]


class RiskSupervisor:
    """Independent pre-trade risk gate and durable kill-switch state machine."""

    def __init__(
        self,
        settings: CupelSettings | None = None,
        *,
        state_path: Path | str | None = None,
        initial_nav: float | None = None,
    ) -> None:
        self.settings = settings or CupelSettings()
        if state_path is None:
            self.state_path = self.settings.artifacts_dir / "risk_supervisor_state.sqlite"
        else:
            self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._use_json = self.state_path.suffix.lower() == ".json"

        self._level: KillSwitchLevel = KillSwitchLevel.NORMAL
        self._high_water_mark: float = float(
            initial_nav if initial_nav is not None else self.settings.capital_usd
        )
        self._last_nav: float = self._high_water_mark
        self._last_daily_pnl_pct: float = 0.0
        self._triggered_reason: str = ""
        self._triggered_at: str | None = None
        self._audit_log: list[dict[str, Any]] = []

        if self._use_json:
            self._load_or_init_json()
        else:
            self._init_sqlite()
            self._load_or_init_sqlite()

    # ------------------------------------------------------------------
    # Public Properties
    # ------------------------------------------------------------------

    @property
    def level(self) -> KillSwitchLevel:
        return self._level

    @property
    def high_water_mark(self) -> float:
        return self._high_water_mark

    @property
    def last_nav(self) -> float:
        return self._last_nav

    @property
    def triggered_reason(self) -> str:
        return self._triggered_reason

    @property
    def current_drawdown_pct(self) -> float:
        if self._high_water_mark <= 0.0:
            return 0.0
        return (self._last_nav - self._high_water_mark) / self._high_water_mark

    # ------------------------------------------------------------------
    # Durable Persistence (SQLite default, JSON optional)
    # ------------------------------------------------------------------

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.state_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS supervisor_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    level INTEGER NOT NULL,
                    high_water_mark REAL NOT NULL,
                    last_nav REAL NOT NULL,
                    last_daily_pnl_pct REAL NOT NULL,
                    triggered_reason TEXT NOT NULL,
                    triggered_at TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kill_switch_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time TEXT NOT NULL,
                    action TEXT NOT NULL,
                    previous_level INTEGER NOT NULL,
                    new_level INTEGER NOT NULL,
                    nav REAL NOT NULL,
                    high_water_mark REAL NOT NULL,
                    note TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_or_init_sqlite(self) -> None:
        with sqlite3.connect(self.state_path) as conn:
            row = conn.execute(
                """
                SELECT level, high_water_mark, last_nav, last_daily_pnl_pct,
                       triggered_reason, triggered_at
                FROM supervisor_state WHERE id = 1
                """
            ).fetchone()
            if row is not None:
                self._level = KillSwitchLevel(int(row[0]))
                self._high_water_mark = float(row[1])
                self._last_nav = float(row[2])
                self._last_daily_pnl_pct = float(row[3])
                self._triggered_reason = str(row[4])
                self._triggered_at = str(row[5]) if row[5] is not None else None
            else:
                self._persist_sqlite()

    def _persist_sqlite(self, audit_entry: dict[str, Any] | None = None) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with sqlite3.connect(self.state_path) as conn:
            conn.execute(
                """
                INSERT INTO supervisor_state (
                    id, level, high_water_mark, last_nav, last_daily_pnl_pct,
                    triggered_reason, triggered_at, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    level = excluded.level,
                    high_water_mark = excluded.high_water_mark,
                    last_nav = excluded.last_nav,
                    last_daily_pnl_pct = excluded.last_daily_pnl_pct,
                    triggered_reason = excluded.triggered_reason,
                    triggered_at = excluded.triggered_at,
                    updated_at = excluded.updated_at
                """,
                (
                    int(self._level),
                    self._high_water_mark,
                    self._last_nav,
                    self._last_daily_pnl_pct,
                    self._triggered_reason,
                    self._triggered_at,
                    now_iso,
                ),
            )
            if audit_entry is not None:
                conn.execute(
                    """
                    INSERT INTO kill_switch_audit (
                        event_time, action, previous_level, new_level,
                        nav, high_water_mark, note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit_entry["event_time"],
                        audit_entry["action"],
                        int(audit_entry["previous_level"]),
                        int(audit_entry["new_level"]),
                        float(audit_entry["nav"]),
                        float(audit_entry["high_water_mark"]),
                        str(audit_entry["note"]),
                    ),
                )
            conn.commit()

    def _load_or_init_json(self) -> None:
        if self.state_path.exists():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._level = KillSwitchLevel(int(payload["level"]))
            self._high_water_mark = float(payload["high_water_mark"])
            self._last_nav = float(payload["last_nav"])
            self._last_daily_pnl_pct = float(payload.get("last_daily_pnl_pct", 0.0))
            self._triggered_reason = str(payload.get("triggered_reason", ""))
            self._triggered_at = payload.get("triggered_at")
            self._audit_log = list(payload.get("audit_log", []))
        else:
            self._persist_json()

    def _persist_json(self, audit_entry: dict[str, Any] | None = None) -> None:
        if audit_entry is not None:
            self._audit_log.append(audit_entry)
        payload = {
            "level": int(self._level),
            "level_name": self._level.name,
            "high_water_mark": self._high_water_mark,
            "last_nav": self._last_nav,
            "last_daily_pnl_pct": self._last_daily_pnl_pct,
            "triggered_reason": self._triggered_reason,
            "triggered_at": self._triggered_at,
            "updated_at": datetime.now(UTC).isoformat(),
            "audit_log": self._audit_log,
        }
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.state_path)

    def _persist(self, audit_entry: dict[str, Any] | None = None) -> None:
        if self._use_json:
            self._persist_json(audit_entry)
        else:
            self._persist_sqlite(audit_entry)

    def set_operator_level(self, level: KillSwitchLevel, reason: str = "") -> KillSwitchLevel:
        """Set the durable kill-switch level from the portal or an operator action."""
        previous = self._level
        self._level = level
        self._triggered_reason = reason
        self._triggered_at = (
            datetime.now(UTC).isoformat() if level != KillSwitchLevel.NORMAL else None
        )
        self._persist(
            {
                "event_time": datetime.now(UTC).isoformat(),
                "action": "operator_set",
                "previous_level": int(previous),
                "new_level": int(self._level),
                "nav": self._last_nav,
                "high_water_mark": self._high_water_mark,
                "note": reason,
            }
        )
        return self._level

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Return the durable audit trail of kill-switch escalations and operator resets."""
        if self._use_json:
            return list(self._audit_log)
        with sqlite3.connect(self.state_path) as conn:
            rows = conn.execute(
                """
                SELECT event_time, action, previous_level, new_level, nav, high_water_mark, note
                FROM kill_switch_audit ORDER BY seq ASC
                """
            ).fetchall()
        return [
            {
                "event_time": r[0],
                "action": r[1],
                "previous_level": int(r[2]),
                "new_level": int(r[3]),
                "nav": float(r[4]),
                "high_water_mark": float(r[5]),
                "note": r[6],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Kill-Switch State Machine
    # ------------------------------------------------------------------

    def update_portfolio_state(
        self,
        current_nav: float,
        *,
        daily_pnl_pct: float | None = None,
        start_of_day_nav: float | None = None,
    ) -> KillSwitchLevel:
        """Update NAV / HWM and monotonically escalate kill-switch level if breached."""
        prev_level = self._level
        prev_nav = self._last_nav
        self._last_nav = float(current_nav)
        if current_nav > self._high_water_mark:
            self._high_water_mark = float(current_nav)

        if daily_pnl_pct is not None:
            daily_ret = float(daily_pnl_pct)
        elif start_of_day_nav is not None and start_of_day_nav > 0.0:
            daily_ret = (current_nav - start_of_day_nav) / start_of_day_nav
        elif prev_nav > 0.0:
            daily_ret = (current_nav - prev_nav) / prev_nav
        else:
            daily_ret = 0.0
        self._last_daily_pnl_pct = daily_ret

        if current_nav <= 0.0 or self._high_water_mark <= 0.0:
            dd_pct = -1.0
        else:
            dd_pct = (current_nav - self._high_water_mark) / self._high_water_mark

        candidate = KillSwitchLevel.NORMAL
        reason = ""
        if dd_pct <= self.settings.hard_dd_pct:
            candidate = KillSwitchLevel.HARD_FLATTEN
            reason = (
                f"Hard drawdown breach: dd={dd_pct:.4%} <= "
                f"hard_dd_pct={self.settings.hard_dd_pct:.4%}"
            )
        elif dd_pct <= self.settings.soft_dd_pct:
            candidate = KillSwitchLevel.SOFT_DERISK
            reason = (
                f"Soft drawdown breach: dd={dd_pct:.4%} <= "
                f"soft_dd_pct={self.settings.soft_dd_pct:.4%}"
            )
        elif daily_ret <= self.settings.daily_kill_pct:
            candidate = KillSwitchLevel.DAILY_HALT
            reason = (
                f"Daily PnL kill breach: daily_pnl={daily_ret:.4%} <= "
                f"daily_kill_pct={self.settings.daily_kill_pct:.4%}"
            )

        audit_entry: dict[str, Any] | None = None
        if candidate > self._level:
            now_iso = datetime.now(UTC).isoformat()
            self._level = candidate
            self._triggered_reason = reason
            self._triggered_at = now_iso
            audit_entry = {
                "event_time": now_iso,
                "action": "escalate",
                "previous_level": int(prev_level),
                "new_level": int(self._level),
                "nav": self._last_nav,
                "high_water_mark": self._high_water_mark,
                "note": reason,
            }

        self._persist(audit_entry)
        return self._level

    def reset_kill_switch(
        self,
        operator_note: str,
        *,
        new_high_water_mark: float | None = None,
    ) -> KillSwitchLevel:
        """Explicitly clear an active kill switch with mandatory operator audit note."""
        note = operator_note.strip()
        if not note:
            raise ValueError("operator_note must be a non-empty audit reason.")

        prev_level = self._level
        if new_high_water_mark is not None:
            if new_high_water_mark <= 0.0:
                raise ValueError("new_high_water_mark must be > 0.")
            self._high_water_mark = float(new_high_water_mark)

        now_iso = datetime.now(UTC).isoformat()
        self._level = KillSwitchLevel.NORMAL
        self._triggered_reason = ""
        self._triggered_at = None
        audit_entry = {
            "event_time": now_iso,
            "action": "operator_reset",
            "previous_level": int(prev_level),
            "new_level": int(KillSwitchLevel.NORMAL),
            "nav": self._last_nav,
            "high_water_mark": self._high_water_mark,
            "note": note,
        }
        self._persist(audit_entry)
        return self._level

    # ------------------------------------------------------------------
    # Weight Transformation Under Active Kill Switches
    # ------------------------------------------------------------------

    def apply_kill_switch(
        self,
        target_weights: Sequence[PortfolioWeight],
        *,
        current_weights: Mapping[str, float] | Sequence[PortfolioWeight] | None = None,
        permaticker_map: Mapping[str, int] | None = None,
        as_of_date: date | None = None,
    ) -> list[PortfolioWeight]:
        """Transform target weights according to the active kill-switch level."""
        curr_map = _normalize_current_weights(current_weights)
        rebal_date = (
            as_of_date
            or (target_weights[0].date if target_weights else datetime.now(UTC).date())
        )

        if self._level == KillSwitchLevel.NORMAL:
            return list(target_weights)

        if self._level == KillSwitchLevel.HARD_FLATTEN:
            flattened: list[PortfolioWeight] = []
            seen: set[str] = set()
            for pw in target_weights:
                seen.add(pw.ticker)
                flattened.append(
                    PortfolioWeight(
                        date=pw.date,
                        permaticker=pw.permaticker,
                        ticker=pw.ticker,
                        target_weight=0.0,
                        side="flat",
                        is_hedge=pw.is_hedge,
                    )
                )
            for ticker, curr_w in curr_map.items():
                if ticker in seen or abs(curr_w) <= _EPS:
                    continue
                perm = (permaticker_map or {}).get(ticker, 0)
                flattened.append(
                    PortfolioWeight(
                        date=rebal_date,
                        permaticker=perm,
                        ticker=ticker,
                        target_weight=0.0,
                        side="flat",
                        is_hedge=(ticker.upper() == HEDGE_TICKER),
                    )
                )
            return flattened

        if self._level == KillSwitchLevel.SOFT_DERISK:
            scaled: list[PortfolioWeight] = []
            for pw in target_weights:
                new_w = round(pw.target_weight * 0.5, 6)
                side = "long" if new_w > _EPS else ("short" if new_w < -_EPS else "flat")
                scaled.append(
                    PortfolioWeight(
                        date=pw.date,
                        permaticker=pw.permaticker,
                        ticker=pw.ticker,
                        target_weight=0.0 if side == "flat" else new_w,
                        side=side,  # type: ignore[arg-type]
                        is_hedge=pw.is_hedge,
                    )
                )
            return scaled

        # DAILY_HALT: freeze new entries and block any increase in absolute exposure
        halted: list[PortfolioWeight] = []
        for pw in target_weights:
            curr_w = curr_map.get(pw.ticker, 0.0)
            if abs(curr_w) <= _EPS:
                clamped_w = 0.0
            elif (pw.target_weight * curr_w) < 0.0:
                # Prevent sign flip into new opposite-direction risk
                clamped_w = 0.0
            elif abs(pw.target_weight) > abs(curr_w):
                clamped_w = curr_w
            else:
                clamped_w = pw.target_weight
            clamped_w = round(clamped_w, 6)
            side = "long" if clamped_w > _EPS else ("short" if clamped_w < -_EPS else "flat")
            halted.append(
                PortfolioWeight(
                    date=pw.date,
                    permaticker=pw.permaticker,
                    ticker=pw.ticker,
                    target_weight=0.0 if side == "flat" else clamped_w,
                    side=side,  # type: ignore[arg-type]
                    is_hedge=pw.is_hedge,
                )
            )
        return halted

    # ------------------------------------------------------------------
    # Pre-Trade Risk Evaluation
    # ------------------------------------------------------------------

    def check_pre_trade(
        self,
        weights: Sequence[PortfolioWeight],
        *,
        sector_map: Mapping[str, str] | Mapping[int, str] | None = None,
        current_nav: float | None = None,
        daily_pnl_pct: float | None = None,
        start_of_day_nav: float | None = None,
        current_weights: Mapping[str, float] | Sequence[PortfolioWeight] | None = None,
        check_position_count: bool = True,
    ) -> RiskCheckResult:
        """Evaluate all pre-trade portfolio limits and active kill-switch rules."""
        if current_nav is not None:
            self.update_portfolio_state(
                current_nav,
                daily_pnl_pct=daily_pnl_pct,
                start_of_day_nav=start_of_day_nav,
            )
        elif daily_pnl_pct is not None:
            self.update_portfolio_state(self._last_nav, daily_pnl_pct=daily_pnl_pct)

        gross_leverage = sum(abs(w.target_weight) for w in weights)
        net_exposure = sum(w.target_weight for w in weights)

        non_hedge = [w for w in weights if not w.is_hedge]
        active_non_hedge = [w for w in non_hedge if abs(w.target_weight) > _EPS]
        max_single = max((abs(w.target_weight) for w in non_hedge), default=0.0)

        sector_totals: dict[str, float] = {}
        violations: list[str] = []
        if active_non_hedge and sector_map is None:
            violations.append(
                "sector_map is required for a non-flat equity book so the "
                "20% sector cap can be checked"
            )
        elif sector_map is not None:
            for w in non_hedge:
                sector = sector_map.get(w.ticker)  # type: ignore[arg-type]
                if sector is None:
                    sector = sector_map.get(w.permaticker)  # type: ignore[arg-type]
                if sector is None and abs(w.target_weight) > _EPS:
                    violations.append(f"Missing sector for {w.ticker}")
                    continue
                if sector is not None:
                    sector_totals[str(sector)] = sector_totals.get(str(sector), 0.0) + abs(
                        w.target_weight
                    )
        max_sector = max(sector_totals.values(), default=0.0)

        # 1. Structural Stage 1 portfolio limits
        if max_single > self.settings.max_single_weight + _EPS:
            violations.append(
                f"Single-name weight {max_single:.4f} exceeds max_single_weight "
                f"{self.settings.max_single_weight:.4f}"
            )
        if max_sector > self.settings.max_sector_weight + _EPS:
            violations.append(
                f"Sector weight {max_sector:.4f} exceeds max_sector_weight "
                f"{self.settings.max_sector_weight:.4f}"
            )
        if gross_leverage > self.settings.max_gross_leverage + _EPS:
            violations.append(
                f"Gross leverage {gross_leverage:.4f} exceeds max_gross_leverage "
                f"{self.settings.max_gross_leverage:.4f}"
            )

        # 2. Kill-switch level enforcement
        if self._level == KillSwitchLevel.HARD_FLATTEN:
            if gross_leverage > _EPS:
                violations.append(
                    f"HARD_FLATTEN active ({self._triggered_reason}): "
                    f"non-zero gross leverage {gross_leverage:.4f} rejected; must flatten to 0.0"
                )
        elif self._level == KillSwitchLevel.DAILY_HALT:
            curr_map = _normalize_current_weights(current_weights)
            for w in weights:
                curr_w = curr_map.get(w.ticker, 0.0)
                if abs(curr_w) <= _EPS and abs(w.target_weight) > _EPS:
                    violations.append(
                        f"DAILY_HALT active: new entry for {w.ticker} "
                        f"({w.target_weight:.4f}) halted"
                    )
                elif (w.target_weight * curr_w) < -_EPS:
                    violations.append(
                        f"DAILY_HALT active: sign reversal for {w.ticker} "
                        f"({curr_w:.4f} -> {w.target_weight:.4f}) halted"
                    )
                elif abs(w.target_weight) > abs(curr_w) + _EPS:
                    violations.append(
                        f"DAILY_HALT active: exposure increase for {w.ticker} "
                        f"({curr_w:.4f} -> {w.target_weight:.4f}) halted"
                    )
        elif self._level == KillSwitchLevel.SOFT_DERISK:
            derisk_gross_cap = 0.5 * self.settings.max_gross_leverage
            if gross_leverage > derisk_gross_cap + _EPS:
                violations.append(
                    f"SOFT_DERISK active: gross leverage {gross_leverage:.4f} exceeds "
                    f"50% throttled cap {derisk_gross_cap:.4f}"
                )

        # 3. Position count bounds (applies when actively deployed, not flattened/halted)
        if check_position_count and self._level in (
            KillSwitchLevel.NORMAL,
            KillSwitchLevel.SOFT_DERISK,
        ):
            n_active = len(active_non_hedge)
            if n_active > self.settings.max_positions:
                violations.append(
                    f"Active equity count {n_active} exceeds max_positions "
                    f"{self.settings.max_positions}"
                )
            if n_active < self.settings.min_positions:
                violations.append(
                    f"Active equity count {n_active} below min_positions "
                    f"{self.settings.min_positions}"
                )

        return RiskCheckResult(
            approved=(len(violations) == 0),
            kill_switch_level=self._level.to_schema_literal(),
            gross_leverage=round(gross_leverage, 8),
            net_exposure=round(net_exposure, 8),
            max_single_weight=round(max_single, 8),
            max_sector_weight=round(max_sector, 8),
            violations=violations,
        )


def _normalize_current_weights(
    current_weights: Mapping[str, float] | Sequence[PortfolioWeight] | None,
) -> dict[str, float]:
    if current_weights is None:
        return {}
    if isinstance(current_weights, Mapping):
        return {str(k): float(v) for k, v in current_weights.items()}
    return {pw.ticker: float(pw.target_weight) for pw in current_weights}

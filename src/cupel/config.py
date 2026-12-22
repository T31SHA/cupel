"""Canonical shared configuration for Project Cupel (Phases 0-4)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class CupelSettings(BaseSettings):
    """Application settings shared across PIT data, research, portfolio, execution, and API."""

    model_config = SettingsConfigDict(
        env_prefix="CUPEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage paths
    data_dir: Path = Field(
        default=Path("data/pit"),
        description="Root directory for PIT Parquet lake.",
    )
    artifacts_dir: Path = Field(
        default=Path("artifacts"),
        description="Root directory for model artifacts, validation reports, and ledgers.",
    )

    # Stage 1 mandate & portfolio constraints ($10k-$25k long-only/biased + SPY hedge)
    capital_usd: float = Field(default=20_000.0, gt=0.0)
    max_positions: int = Field(default=35, ge=1)
    min_positions: int = Field(default=15, ge=1)
    max_single_weight: float = Field(default=0.05, gt=0.0, le=1.0)
    max_sector_weight: float = Field(default=0.20, gt=0.0, le=1.0)
    max_gross_leverage: float = Field(default=1.5, gt=0.0, le=2.0)

    # Risk kill-switches (negative return / drawdown thresholds)
    daily_kill_pct: float = Field(default=-0.02, lt=0.0, ge=-1.0)
    soft_dd_pct: float = Field(default=-0.08, lt=0.0, ge=-1.0)
    hard_dd_pct: float = Field(default=-0.12, lt=0.0, ge=-1.0)

    # External data provider credentials
    sharadar_api_key: str | None = Field(default=None)
    fred_api_key: str | None = Field(default=None)

    @model_validator(mode="before")
    @classmethod
    def _accept_unprefixed_aliases(cls, data: object) -> object:
        """Accept README aliases `SHARADAR_API_KEY` and `FRED_API_KEY` beside `CUPEL_*`."""
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if not merged.get("sharadar_api_key"):
            alias = os.environ.get("SHARADAR_API_KEY") or os.environ.get("CUPEL_SHARADAR_API_KEY")
            if alias:
                merged["sharadar_api_key"] = alias
        if not merged.get("fred_api_key"):
            alias = os.environ.get("FRED_API_KEY") or os.environ.get("CUPEL_FRED_API_KEY")
            if alias:
                merged["fred_api_key"] = alias
        return merged

    @model_validator(mode="after")
    def _validate_bounds(self) -> CupelSettings:
        if self.min_positions > self.max_positions:
            raise ValueError(
                f"min_positions ({self.min_positions}) must be <= "
                f"max_positions ({self.max_positions})"
            )
        if not (self.hard_dd_pct < self.soft_dd_pct < 0.0):
            raise ValueError(
                f"Expected hard_dd_pct ({self.hard_dd_pct}) < soft_dd_pct ({self.soft_dd_pct}) < 0"
            )
        return self

    def ensure_dirs(self) -> None:
        """Create configured data and artifacts directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> CupelSettings:
    """Return a cached CupelSettings instance loaded from environment/.env."""
    return CupelSettings()

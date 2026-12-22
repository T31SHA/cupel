"""Phase 3: Alternative Data NLP, Temporal Volatility Forecaster & Track B Climate/Geospatial ML."""

from __future__ import annotations

from cupel.signals.combiner import blend_orthogonal_signals, evaluate_hard_gate_3
from cupel.signals.dl_vol import REGIME_THROTTLES, TemporalVolForecaster, VolForecast, VolRegime
from cupel.signals.geospatial import (
    CLIMATE_COLUMNS,
    DEFAULT_PUBLICATION_LAG_DAYS,
    NASA_POWER_DAILY_URL,
    NASA_POWER_PARAMETERS,
    REGIONS,
    NasaPowerClient,
    RegionSpec,
    build_geospatial_alpha_signals,
    generate_synthetic_climate_grid,
    to_alpha_predictions,
)
from cupel.signals.nlp import (
    Filing8KEvent,
    Filing8KExtractor,
    FinBERTScorer,
    KnowledgeCutoffViolationError,
    SentimentScore,
    assert_post_cutoff,
    build_pit_nlp_features,
)

__all__ = [
    "CLIMATE_COLUMNS",
    "DEFAULT_PUBLICATION_LAG_DAYS",
    "NASA_POWER_DAILY_URL",
    "NASA_POWER_PARAMETERS",
    "REGIME_THROTTLES",
    "REGIONS",
    "Filing8KEvent",
    "Filing8KExtractor",
    "FinBERTScorer",
    "KnowledgeCutoffViolationError",
    "NasaPowerClient",
    "RegionSpec",
    "SentimentScore",
    "TemporalVolForecaster",
    "VolForecast",
    "VolRegime",
    "assert_post_cutoff",
    "blend_orthogonal_signals",
    "build_geospatial_alpha_signals",
    "build_pit_nlp_features",
    "evaluate_hard_gate_3",
    "generate_synthetic_climate_grid",
    "to_alpha_predictions",
]

"""Two-Tier Financial NLP with Strict Bitemporal PIT & LLM Knowledge-Cutoff Guards."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from cupel.data.pit_store import (
    MARKET_TZ,
    decision_timestamp_utc,
    next_trading_day_open_utc,
    to_date,
)

# ---------------------------------------------------------------------------
# Anti-Leakage LLM Knowledge-Cutoff Guard
# ---------------------------------------------------------------------------


class KnowledgeCutoffViolationError(RuntimeError):
    """Raised when an LLM extractor attempts to score data on or before its training cutoff."""

    def __init__(
        self,
        available_time: datetime,
        model_cutoff_date: date | datetime,
        *,
        model_id: str = "",
    ) -> None:
        self.available_time = available_time
        self.model_cutoff_date = model_cutoff_date
        self.model_id = model_id
        model_label = f" for model '{model_id}'" if model_id else ""
        super().__init__(
            f"LLM knowledge-cutoff violation{model_label}: item available_time "
            f"({available_time.isoformat()}) is on or before model_cutoff_date "
            f"({model_cutoff_date.isoformat()}). Scoring pre-cutoff items causes leakage."
        )


def _to_utc_dt(value: date | datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return decision_timestamp_utc(value)


def _cutoff_to_utc_dt(cutoff: date | datetime | str) -> datetime:
    if isinstance(cutoff, datetime):
        return cutoff.astimezone(UTC) if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
    d = to_date(cutoff)
    return datetime.combine(d, time(23, 59, 59, 999999), tzinfo=UTC)


def assert_post_cutoff(
    available_time: datetime,
    model_cutoff_date: date | datetime | str | None,
    *,
    model_id: str = "",
) -> None:
    """Enforce `available_time > model_cutoff_date` before invoking any LLM extractor."""
    if model_cutoff_date is None:
        return
    avail_utc = _to_utc_dt(available_time)
    cutoff_utc = _cutoff_to_utc_dt(model_cutoff_date)
    if avail_utc <= cutoff_utc:
        cutoff_ref: date | datetime = (
            model_cutoff_date
            if isinstance(model_cutoff_date, (date, datetime))
            else to_date(model_cutoff_date)
        )
        raise KnowledgeCutoffViolationError(avail_utc, cutoff_ref, model_id=model_id)


# ---------------------------------------------------------------------------
# Tier 1: FinBERT / Deterministic Financial-Lexicon Scorer
# ---------------------------------------------------------------------------

_POSITIVE_PHRASES: dict[str, float] = {
    "above consensus": 1.6,
    "beat expectations": 1.6,
    "beats expectations": 1.6,
    "beat estimates": 1.5,
    "beats estimates": 1.5,
    "exceeded expectations": 1.6,
    "raised guidance": 1.8,
    "raises guidance": 1.8,
    "raised outlook": 1.7,
    "raises outlook": 1.7,
    "raised full-year": 1.8,
    "margin expansion": 1.4,
    "record revenue": 1.5,
    "record earnings": 1.6,
    "free cash flow": 0.9,
    "debt reduction": 1.1,
    "share repurchase": 1.1,
    "dividend increase": 1.2,
    "fda approval": 1.8,
}

_NEGATIVE_PHRASES: dict[str, float] = {
    "below consensus": 1.6,
    "missed expectations": 1.6,
    "misses expectations": 1.6,
    "missed estimates": 1.5,
    "misses estimates": 1.5,
    "cut guidance": 1.8,
    "cuts guidance": 1.8,
    "lowered guidance": 1.8,
    "lowers guidance": 1.8,
    "lowered outlook": 1.7,
    "cut outlook": 1.7,
    "margin compression": 1.4,
    "material weakness": 1.9,
    "going concern": 2.2,
    "non-reliance": 2.0,
    "cybersecurity incident": 1.5,
    "sec investigation": 1.8,
    "class action": 1.3,
    "chapter 11": 2.5,
}

_POSITIVE_WORDS: dict[str, float] = {
    "beat": 1.2,
    "beats": 1.2,
    "beating": 1.1,
    "exceed": 1.1,
    "exceeded": 1.2,
    "exceeds": 1.2,
    "outperform": 1.3,
    "outperformed": 1.3,
    "outperformance": 1.2,
    "raised": 1.1,
    "raises": 1.1,
    "upgrade": 1.2,
    "upgraded": 1.2,
    "record": 0.9,
    "growth": 0.9,
    "growing": 0.8,
    "expansion": 1.0,
    "expanded": 1.0,
    "strong": 1.0,
    "stronger": 1.1,
    "robust": 1.1,
    "resilient": 0.9,
    "accelerate": 1.0,
    "accelerated": 1.1,
    "accelerating": 1.1,
    "surge": 1.2,
    "surged": 1.2,
    "soared": 1.2,
    "profit": 0.8,
    "profitable": 0.9,
    "profitability": 0.8,
    "buyback": 1.0,
    "repurchase": 0.9,
    "dividend": 0.7,
    "approval": 1.1,
    "approved": 1.1,
    "breakthrough": 1.3,
    "accretive": 1.1,
    "momentum": 0.8,
    "optimistic": 0.9,
    "favorable": 0.8,
    "improved": 0.9,
    "improvement": 0.9,
}

_NEGATIVE_WORDS: dict[str, float] = {
    "miss": 1.2,
    "missed": 1.3,
    "misses": 1.3,
    "shortfall": 1.3,
    "cut": 1.1,
    "cuts": 1.1,
    "lowered": 1.1,
    "lowers": 1.1,
    "downgrade": 1.3,
    "downgraded": 1.3,
    "weak": 1.1,
    "weaker": 1.1,
    "weakness": 1.1,
    "decline": 1.0,
    "declined": 1.0,
    "declining": 1.0,
    "contraction": 1.2,
    "contracted": 1.1,
    "loss": 1.0,
    "losses": 1.1,
    "impairment": 1.5,
    "writedown": 1.5,
    "restructuring": 1.0,
    "layoffs": 1.2,
    "layoff": 1.2,
    "investigation": 1.3,
    "subpoena": 1.5,
    "litigation": 1.1,
    "lawsuit": 1.1,
    "default": 1.8,
    "defaulted": 1.8,
    "bankruptcy": 2.2,
    "delisting": 1.8,
    "resignation": 1.2,
    "resigned": 1.2,
    "terminated": 1.2,
    "restatement": 1.7,
    "restated": 1.4,
    "recall": 1.3,
    "breach": 1.4,
    "headwinds": 1.0,
    "headwind": 1.0,
    "slump": 1.2,
    "slumped": 1.2,
    "plunge": 1.4,
    "plunged": 1.4,
    "warning": 1.2,
    "delay": 0.9,
    "delayed": 0.9,
    "adverse": 1.1,
    "unfavorable": 1.0,
    "deteriorating": 1.2,
    "deterioration": 1.2,
}

_NEGATORS: frozenset[str] = frozenset(
    {"not", "no", "never", "neither", "nor", "without", "fail", "failed", "unable", "hardly"}
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


class SentimentScore(BaseModel):
    """Normalized sentiment output from Tier-1 financial NLP scorers."""

    model_config = ConfigDict(extra="forbid")

    polarity: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    label: Literal["positive", "neutral", "negative"]
    backend: str


class FinBERTScorer:
    """Financial headline/snippet scorer supporting lazy FinBERT and fast offline lexicon modes."""

    def __init__(
        self,
        *,
        backend: Literal["lexicon", "finbert"] = "lexicon",
        model_name: str = "ProsusAI/finbert",
        device: str | None = None,
    ) -> None:
        if backend not in ("lexicon", "finbert"):
            raise ValueError(f"Unsupported backend: {backend!r}. Expected 'lexicon' or 'finbert'.")
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self._pipeline: Any | None = None

    def _get_hf_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "FinBERTScorer(backend='finbert') requires optional dependency `transformers`. "
                "Install with `uv sync --extra nlp` or use `backend='lexicon'` for offline runs."
            ) from exc
        kwargs: dict[str, Any] = {
            "task": "text-classification",
            "model": self.model_name,
            "top_k": None,
            "truncation": True,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        self._pipeline = pipeline(**kwargs)
        return self._pipeline

    @staticmethod
    def _score_lexicon(text: str) -> SentimentScore:
        cleaned = text.strip().lower()
        if not cleaned:
            return SentimentScore(
                polarity=0.0,
                confidence=0.0,
                label="neutral",
                backend="lexicon",
            )

        pos_weight = 0.0
        neg_weight = 0.0
        matched_cues = 0

        # Phrase matching first (bigrams/trigrams carry high domain precision)
        for phrase, weight in _POSITIVE_PHRASES.items():
            if phrase in cleaned:
                pos_weight += weight
                matched_cues += 1
        for phrase, weight in _NEGATIVE_PHRASES.items():
            if phrase in cleaned:
                neg_weight += weight
                matched_cues += 1

        tokens = _TOKEN_RE.findall(cleaned)
        negate_window = 0
        for tok in tokens:
            if tok in _NEGATORS:
                negate_window = 2
                continue
            w_pos = _POSITIVE_WORDS.get(tok, 0.0)
            w_neg = _NEGATIVE_WORDS.get(tok, 0.0)
            if w_pos > 0.0:
                if negate_window > 0:
                    neg_weight += w_pos * 0.85
                else:
                    pos_weight += w_pos
                matched_cues += 1
                negate_window = 0
            elif w_neg > 0.0:
                if negate_window > 0:
                    pos_weight += w_neg * 0.65
                else:
                    neg_weight += w_neg
                matched_cues += 1
                negate_window = 0
            elif negate_window > 0:
                negate_window -= 1

        total_weight = pos_weight + neg_weight
        if total_weight <= 0.0:
            return SentimentScore(
                polarity=0.0,
                confidence=0.15,
                label="neutral",
                backend="lexicon",
            )

        net = pos_weight - neg_weight
        polarity = float(np.clip(np.tanh(net / 2.5), -1.0, 1.0))
        purity = abs(net) / total_weight
        density = min(1.0, matched_cues / max(4.0, len(tokens) * 0.25))
        confidence = float(np.clip(0.25 + 0.50 * purity + 0.23 * density, 0.0, 0.98))

        if polarity > 0.08:
            label: Literal["positive", "neutral", "negative"] = "positive"
        elif polarity < -0.08:
            label = "negative"
        else:
            label = "neutral"

        return SentimentScore(
            polarity=round(polarity, 6),
            confidence=round(confidence, 6),
            label=label,
            backend="lexicon",
        )

    def score(self, text: str) -> SentimentScore:
        """Score a single financial headline or snippet."""
        if self.backend == "lexicon":
            return self._score_lexicon(text)
        return self.score_batch([text])[0]

    def score_batch(self, texts: Sequence[str]) -> list[SentimentScore]:
        """Score a sequence of financial headlines/snippets."""
        if not texts:
            return []
        if self.backend == "lexicon":
            return [self._score_lexicon(t) for t in texts]

        hf_pipe = self._get_hf_pipeline()
        raw_outputs = hf_pipe(list(texts))
        results: list[SentimentScore] = []
        for probs_list in raw_outputs:
            probs = {entry["label"].lower(): float(entry["score"]) for entry in probs_list}
            p_pos = probs.get("positive", 0.0)
            p_neg = probs.get("negative", 0.0)
            p_neu = probs.get("neutral", 0.0)
            polarity = float(np.clip(p_pos - p_neg, -1.0, 1.0))
            confidence = float(np.clip(max(p_pos, p_neg, p_neu), 0.0, 1.0))
            if p_pos >= p_neg and p_pos >= p_neu:
                label: Literal["positive", "neutral", "negative"] = "positive"
            elif p_neg >= p_pos and p_neg >= p_neu:
                label = "negative"
            else:
                label = "neutral"
            results.append(
                SentimentScore(
                    polarity=round(polarity, 6),
                    confidence=round(confidence, 6),
                    label=label,
                    backend="finbert",
                )
            )
        return results


# ---------------------------------------------------------------------------
# Tier 2: Timestamp-Strict SEC 8-K Event Extractor
# ---------------------------------------------------------------------------

SEC_8K_ITEM_TYPES: dict[str, str] = {
    "1.01": "material_agreement",
    "1.02": "agreement_termination",
    "1.03": "bankruptcy_receivership",
    "1.05": "cybersecurity_incident",
    "2.01": "acquisition_disposition",
    "2.02": "earnings_release",
    "2.05": "restructuring_exit",
    "2.06": "material_impairment",
    "4.01": "auditor_change",
    "4.02": "non_reliance_restatement",
    "5.02": "executive_departure",
    "7.01": "regulation_fd",
    "8.01": "other_events",
}

_ITEM_PRIOR_SENTIMENT: dict[str, float] = {
    "1.03": -0.85,
    "1.05": -0.45,
    "2.05": -0.30,
    "2.06": -0.55,
    "4.02": -0.75,
    "5.02": -0.25,
}

_ITEM_CODE_RE = re.compile(r"\bitem\s+(\d+\.\d{2})\b", re.IGNORECASE)
_GUIDANCE_RAISE_RE = re.compile(
    r"\b(?:rais(?:ed|es|ing)|increas(?:ed|es|ing)|boost(?:ed|s)|lift(?:ed|s)|upward)\b.{0,40}"
    r"\b(?:guidance|outlook|forecast|target|full[- ]year)\b|"
    r"\b(?:guidance|outlook|forecast)\b.{0,30}\b(?:raised|increased|higher|above)\b",
    re.IGNORECASE,
)
_GUIDANCE_LOWER_RE = re.compile(
    r"\b(?:cut(?:s|ting)?|lower(?:ed|s|ing)|reduc(?:ed|es|ing)|trim(?:med|s)|slash(?:ed|es)|withdraw(?:n|s)?)\b"
    r".{0,40}\b(?:guidance|outlook|forecast|target|full[- ]year)\b|"
    r"\b(?:guidance|outlook|forecast)\b.{0,30}\b(?:cut|lowered|reduced|below|withdrawn)\b",
    re.IGNORECASE,
)
_GUIDANCE_MAINTAIN_RE = re.compile(
    r"\b(?:reaffirm(?:ed|s|ing)|maintain(?:ed|s|ing)|reiterat(?:ed|s|ing)|confirm(?:ed|s|ing))\b"
    r".{0,40}\b(?:guidance|outlook|forecast|target|full[- ]year)\b",
    re.IGNORECASE,
)


class Filing8KEvent(BaseModel):
    """Structured SEC Form 8-K event record with strict T+1 bitemporal timestamps."""

    model_config = ConfigDict(extra="forbid")

    permaticker: int | None = None
    ticker: str
    item_code: str
    event_type: str
    sentiment: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    guidance_direction: Literal["raised", "maintained", "lowered", "none"]
    event_time: datetime
    available_time: datetime


class Filing8KExtractor:
    """Timestamp-strict SEC 8-K JSON extractor with T+1 visibility and LLM cutoff guard."""

    def __init__(
        self,
        *,
        model_cutoff_date: date | datetime | str | None = None,
        model_id: str = "cupel-8k-extractor-v1",
        scorer: FinBERTScorer | None = None,
        llm_callable: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.model_cutoff_date = model_cutoff_date
        self.model_id = model_id
        self.scorer = scorer or FinBERTScorer(backend="lexicon")
        self.llm_callable = llm_callable

    @staticmethod
    def compute_t_plus_1_available_time(
        filing_time: date | datetime | str,
    ) -> tuple[datetime, datetime]:
        """Return `(event_time_utc, available_time_utc)` with strict T+1 market-open visibility."""
        if isinstance(filing_time, datetime):
            event_utc = (
                filing_time.astimezone(UTC)
                if filing_time.tzinfo is not None
                else filing_time.replace(tzinfo=UTC)
            )
            filing_date_et = event_utc.astimezone(MARKET_TZ).date()
        else:
            filing_date_et = to_date(filing_time)
            event_utc = decision_timestamp_utc(filing_date_et)

        available_utc = next_trading_day_open_utc(filing_date_et)
        if available_utc < event_utc:
            available_utc = next_trading_day_open_utc(event_utc.astimezone(MARKET_TZ).date())
        return event_utc, available_utc

    @staticmethod
    def _detect_item_code(text: str, explicit_item_code: str | None = None) -> tuple[str, str]:
        if explicit_item_code:
            code = explicit_item_code.strip()
            return code, SEC_8K_ITEM_TYPES.get(code, "other_events")

        match = _ITEM_CODE_RE.search(text)
        if match:
            code = match.group(1)
            return code, SEC_8K_ITEM_TYPES.get(code, "other_events")

        lower = text.lower()
        if any(k in lower for k in ("non-reliance", "restatement", "restated financial")):
            return "4.02", "non_reliance_restatement"
        if any(k in lower for k in ("impairment", "goodwill write-down", "writedown")):
            return "2.06", "material_impairment"
        exec_keys = ("chief executive", "cfo", "resigned", "resignation", "departure")
        if any(k in lower for k in exec_keys):
            return "5.02", "executive_departure"
        earn_keys = ("quarter", "earnings", "eps", "revenue", "results of operations")
        if any(k in lower for k in earn_keys):
            return "2.02", "earnings_release"
        if any(k in lower for k in ("merger", "acquisition", "definitive agreement")):
            return "1.01", "material_agreement"
        return "8.01", "other_events"

    @staticmethod
    def _detect_guidance_direction(
        text: str,
    ) -> Literal["raised", "maintained", "lowered", "none"]:
        if _GUIDANCE_RAISE_RE.search(text):
            return "raised"
        if _GUIDANCE_LOWER_RE.search(text):
            return "lowered"
        if _GUIDANCE_MAINTAIN_RE.search(text):
            return "maintained"
        return "none"

    def extract(
        self,
        *,
        ticker: str,
        text: str,
        filing_time: date | datetime | str,
        permaticker: int | None = None,
        item_code: str | None = None,
        available_time: datetime | None = None,
    ) -> Filing8KEvent:
        """Extract a structured `Filing8KEvent` while enforcing T+1 PIT and LLM cutoff guards."""
        event_utc, t_plus_1_utc = self.compute_t_plus_1_available_time(filing_time)
        if available_time is not None:
            explicit_avail = _to_utc_dt(available_time)
            avail_utc = max(explicit_avail, t_plus_1_utc)
        else:
            avail_utc = t_plus_1_utc

        # Hard anti-leakage guard: reject any pre-cutoff or on-cutoff item before scoring
        assert_post_cutoff(avail_utc, self.model_cutoff_date, model_id=self.model_id)

        if self.llm_callable is not None:
            raw = self.llm_callable(text)
            code = str(raw.get("item_code") or self._detect_item_code(text, item_code)[0])
            ev_type = str(raw.get("event_type") or SEC_8K_ITEM_TYPES.get(code, "other_events"))
            sent = float(np.clip(float(raw.get("sentiment", 0.0)), -1.0, 1.0))
            conf = float(np.clip(float(raw.get("confidence", 0.75)), 0.0, 1.0))
            guidance = raw.get("guidance_direction", "none")
            if guidance not in ("raised", "maintained", "lowered", "none"):
                guidance = "none"
            return Filing8KEvent(
                permaticker=permaticker,
                ticker=ticker,
                item_code=code,
                event_type=ev_type,
                sentiment=round(sent, 6),
                confidence=round(conf, 6),
                guidance_direction=guidance,
                event_time=event_utc,
                available_time=avail_utc,
            )

        code, ev_type = self._detect_item_code(text, item_code)
        guidance = self._detect_guidance_direction(text)
        score = self.scorer.score(text)

        prior = _ITEM_PRIOR_SENTIMENT.get(code)
        sentiment = score.polarity
        if prior is not None:
            sentiment = float(np.clip(0.75 * sentiment + 0.25 * prior, -1.0, 1.0))
        if guidance == "raised":
            sentiment = float(np.clip(sentiment + 0.15, -1.0, 1.0))
        elif guidance == "lowered":
            sentiment = float(np.clip(sentiment - 0.15, -1.0, 1.0))

        return Filing8KEvent(
            permaticker=permaticker,
            ticker=ticker,
            item_code=code,
            event_type=ev_type,
            sentiment=round(sentiment, 6),
            confidence=score.confidence,
            guidance_direction=guidance,
            event_time=event_utc,
            available_time=avail_utc,
        )

    def extract_batch(self, filings: Sequence[dict[str, Any]]) -> pl.DataFrame:
        """Extract a batch of SEC 8-K filings into a bitemporal Polars DataFrame."""
        events = [
            self.extract(
                ticker=str(row["ticker"]),
                text=str(row["text"]),
                filing_time=row["filing_time"],
                permaticker=int(row["permaticker"]) if row.get("permaticker") is not None else None,
                item_code=row.get("item_code"),
                available_time=row.get("available_time"),
            )
            for row in filings
        ]
        if not events:
            return pl.DataFrame(
                schema={
                    "permaticker": pl.Int64,
                    "ticker": pl.String,
                    "item_code": pl.String,
                    "event_type": pl.String,
                    "sentiment": pl.Float64,
                    "confidence": pl.Float64,
                    "guidance_direction": pl.String,
                    "event_time": pl.Datetime("us", "UTC"),
                    "available_time": pl.Datetime("us", "UTC"),
                }
            )
        return (
            pl.DataFrame([ev.model_dump() for ev in events])
            .with_columns(
                [
                    pl.col("permaticker").cast(pl.Int64),
                    pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                    pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                ]
            )
            .sort(["available_time", "ticker"])
        )


# ---------------------------------------------------------------------------
# Strict PIT Rolling NLP Feature Aggregation
# ---------------------------------------------------------------------------


def _normalize_available_time(df: pl.DataFrame) -> pl.DataFrame:
    dtype = df.schema["available_time"]
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return df.with_columns(
                pl.col("available_time").dt.cast_time_unit("us").dt.replace_time_zone("UTC")
            )
        return df.with_columns(
            pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC")
        )
    if dtype == pl.Date:
        return df.with_columns(pl.col("available_time").cast(pl.Datetime("us", "UTC")))
    raise TypeError(f"Unsupported available_time dtype: {dtype!r}")


def build_pit_nlp_features(
    events_df: pl.DataFrame,
    as_of_date: date | datetime | str,
) -> pl.DataFrame:
    """Aggregate rolling 5d/21d event sentiment strictly respecting `available_time <= decision_ts`.

    Any event with `available_time > decision_timestamp_utc(as_of_date)` is dropped before
    any aggregation runs, guaranteeing zero look-ahead leakage.
    """
    cutoff_date = to_date(as_of_date)
    decision_ts = decision_timestamp_utc(as_of_date)
    has_perm = "permaticker" in events_df.columns
    group_cols = ["permaticker", "ticker"] if has_perm else ["ticker"]

    empty_schema: dict[str, pl.DataType] = {}
    if has_perm:
        empty_schema["permaticker"] = pl.Int64
    empty_schema.update(
        {
            "ticker": pl.String,
            "date": pl.Date,
            "nlp_sent_5d": pl.Float64,
            "nlp_sent_21d": pl.Float64,
            "nlp_event_count_5d": pl.Int64,
            "nlp_event_count_21d": pl.Int64,
            "nlp_guidance_net_21d": pl.Float64,
            "score": pl.Float64,
        }
    )

    if events_df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    clean = _normalize_available_time(events_df).filter(pl.col("available_time") <= decision_ts)
    if clean.is_empty():
        return pl.DataFrame(schema=empty_schema)

    w5_start = decision_ts - timedelta(days=5)
    w21_start = decision_ts - timedelta(days=21)

    has_conf = "confidence" in clean.columns
    has_guidance = "guidance_direction" in clean.columns

    weight_expr = (
        pl.col("confidence").fill_null(1.0).clip(0.05, 1.0) if has_conf else pl.lit(1.0)
    )
    guidance_num_expr = (
        pl.when(pl.col("guidance_direction") == "raised")
        .then(1.0)
        .when(pl.col("guidance_direction") == "lowered")
        .then(-1.0)
        .otherwise(0.0)
        if has_guidance
        else pl.lit(0.0)
    )

    in_5d = pl.col("available_time") > w5_start
    in_21d = pl.col("available_time") > w21_start

    enriched = clean.with_columns(
        [
            weight_expr.alias("_w"),
            guidance_num_expr.alias("_g"),
            in_5d.alias("_in_5d"),
            in_21d.alias("_in_21d"),
        ]
    )

    agg = enriched.group_by(group_cols).agg(
        [
            pl.when(pl.col("_in_5d"))
            .then(pl.col("sentiment") * pl.col("_w"))
            .otherwise(0.0)
            .sum()
            .alias("_num_5d"),
            pl.when(pl.col("_in_5d")).then(pl.col("_w")).otherwise(0.0).sum().alias("_den_5d"),
            pl.when(pl.col("_in_21d"))
            .then(pl.col("sentiment") * pl.col("_w"))
            .otherwise(0.0)
            .sum()
            .alias("_num_21d"),
            pl.when(pl.col("_in_21d")).then(pl.col("_w")).otherwise(0.0).sum().alias("_den_21d"),
            pl.col("_in_5d").cast(pl.Int64).sum().alias("nlp_event_count_5d"),
            pl.col("_in_21d").cast(pl.Int64).sum().alias("nlp_event_count_21d"),
            pl.when(pl.col("_in_21d"))
            .then(pl.col("_g"))
            .otherwise(0.0)
            .sum()
            .alias("nlp_guidance_net_21d"),
        ]
    )

    result = (
        agg.with_columns(
            [
                pl.lit(cutoff_date).cast(pl.Date).alias("date"),
                pl.when(pl.col("_den_5d") > 0.0)
                .then(pl.col("_num_5d") / pl.col("_den_5d"))
                .otherwise(0.0)
                .alias("nlp_sent_5d"),
                pl.when(pl.col("_den_21d") > 0.0)
                .then(pl.col("_num_21d") / pl.col("_den_21d"))
                .otherwise(0.0)
                .alias("nlp_sent_21d"),
            ]
        )
        .with_columns(
            (0.60 * pl.col("nlp_sent_5d") + 0.40 * pl.col("nlp_sent_21d"))
            .clip(-1.0, 1.0)
            .alias("score")
        )
        .select(list(empty_schema.keys()))
        .sort(group_cols)
    )
    return result

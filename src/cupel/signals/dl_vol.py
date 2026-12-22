"""Multi-Horizon Quantile Volatility & Market Regime Forecaster."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor

from cupel.data.pit_store import decision_timestamp_utc, to_date

VolRegime = Literal["LOW_VOL", "NORMAL", "STRESS"]

REGIME_THROTTLES: dict[VolRegime, float] = {
    "LOW_VOL": 1.0,
    "NORMAL": 0.85,
    "STRESS": 0.50,
}

HORIZONS: tuple[int, ...] = (5, 21)
QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.90)
ANNUALIZATION_FACTOR = float(np.sqrt(252.0))


class VolForecast(BaseModel):
    """Single-date multi-horizon annualized volatility quantile forecast and regime throttle."""

    model_config = ConfigDict(extra="forbid")

    date: date
    horizon_5d_q10: float = Field(ge=0.0)
    horizon_5d_q50: float = Field(ge=0.0)
    horizon_5d_q90: float = Field(ge=0.0)
    horizon_21d_q10: float = Field(ge=0.0)
    horizon_21d_q50: float = Field(ge=0.0)
    horizon_21d_q90: float = Field(ge=0.0)
    regime: VolRegime
    exposure_throttle: float = Field(gt=0.0, le=1.0)


def _compute_causal_vol_features(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly backward-looking HAR-RV + EWMA + downside-vol feature matrix.

    Every feature at index `t` depends exclusively on `close[0 : t + 1]`.
    Returns `(features, log_returns)` aligned to `close`.
    """
    n = len(close)
    log_px = np.log(np.maximum(close.astype(np.float64), 1e-8))
    ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret[1:] = np.diff(log_px)

    abs_ret = np.abs(ret)
    sq_ret = ret * ret
    neg_sq_ret = np.where(ret < 0.0, sq_ret, 0.0)

    def _rolling_rms(arr_sq: np.ndarray, window: int) -> np.ndarray:
        csum = np.cumsum(np.insert(arr_sq, 0, 0.0))
        out = np.empty(n, dtype=np.float64)
        idx = np.arange(n)
        starts = np.maximum(0, idx - window + 1)
        counts = np.maximum(1, idx - starts + 1)
        means = (csum[idx + 1] - csum[starts]) / counts
        out[:] = np.sqrt(np.maximum(means, 1e-12)) * ANNUALIZATION_FACTOR
        return out

    def _ewma_vol(arr_sq: np.ndarray, lam: float) -> np.ndarray:
        out = np.empty(n, dtype=np.float64)
        var = float(arr_sq[1]) if n > 1 and arr_sq[1] > 0.0 else (0.01**2)
        for i in range(n):
            if i > 0:
                var = lam * var + (1.0 - lam) * float(arr_sq[i])
            out[i] = np.sqrt(max(var, 1e-12)) * ANNUALIZATION_FACTOR
        return out

    rv_1d = abs_ret * ANNUALIZATION_FACTOR
    rv_5d = _rolling_rms(sq_ret, 5)
    rv_21d = _rolling_rms(sq_ret, 21)
    rv_63d = _rolling_rms(sq_ret, 63)
    ewma_10d = _ewma_vol(sq_ret, lam=0.88)
    ewma_30d = _ewma_vol(sq_ret, lam=0.94)
    down_21d = _rolling_rms(neg_sq_ret, 21)

    # Causal 21-day drawdown magnitude
    dd_21d = np.zeros(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - 20)
        peak = float(np.max(close[start : i + 1]))
        dd_21d[i] = (peak - float(close[i])) / max(peak, 1e-8)

    vol_ratio_5_63 = rv_5d / np.maximum(rv_63d, 0.02)

    feats = np.column_stack(
        [
            rv_1d,
            rv_5d,
            rv_21d,
            rv_63d,
            ewma_10d,
            ewma_30d,
            down_21d,
            dd_21d,
            vol_ratio_5_63,
        ]
    )
    return feats, ret


def _forward_realized_vol(ret: np.ndarray, horizon: int) -> np.ndarray:
    """Compute forward `h`-day annualized realized volatility over `t+1 .. t+h`."""
    n = len(ret)
    sq = ret * ret
    csum = np.cumsum(np.insert(sq, 0, 0.0))
    target = np.full(n, np.nan, dtype=np.float64)
    if n <= horizon:
        return target
    valid_n = n - horizon
    idx = np.arange(valid_n)
    mean_sq = (csum[idx + horizon + 1] - csum[idx + 1]) / float(horizon)
    target[:valid_n] = np.sqrt(np.maximum(mean_sq, 1e-10)) * ANNUALIZATION_FACTOR
    return target


def _filter_prices_pit(
    prices_df: pl.DataFrame,
    *,
    as_of_date: date | datetime | str | None,
    date_col: str,
) -> pl.DataFrame:
    df = prices_df
    if as_of_date is not None:
        cutoff_date = to_date(as_of_date)
        df = df.filter(pl.col(date_col) <= cutoff_date)
        if "available_time" in df.columns:
            cutoff_ts = decision_timestamp_utc(as_of_date)
            dtype = df.schema["available_time"]
            if isinstance(dtype, pl.Datetime):
                avail_us = pl.col("available_time").dt.cast_time_unit("us")
                avail_expr = (
                    avail_us.dt.replace_time_zone("UTC")
                    if dtype.time_zone is None
                    else avail_us.dt.convert_time_zone("UTC")
                )
                df = df.filter(avail_expr <= cutoff_ts)
    return df.sort(date_col)


class TemporalVolForecaster:
    """Multi-horizon (5d & 21d) quantile volatility & regime forecaster.

    Supports:
      - `backend="har_quantile"` (default): calibrated HAR-RV + EWMA quantile gradient boosting
        that runs deterministically in milliseconds offline.
      - `backend="torch"`: optional PyTorch multi-horizon pinball-loss quantile neural head
        (lazy-imported only when `backend="torch"` is selected).
    """

    def __init__(
        self,
        *,
        backend: Literal["har_quantile", "torch"] = "har_quantile",
        low_vol_threshold: float = 0.145,
        stress_vol_threshold: float = 0.25,
        stress_q90_threshold: float = 0.36,
        min_vol_floor: float = 0.02,
        random_state: int = 42,
        torch_epochs: int = 60,
    ) -> None:
        if backend not in ("har_quantile", "torch"):
            raise ValueError(
                f"Unsupported backend: {backend!r}. Expected 'har_quantile' or 'torch'."
            )
        if not (0.0 < low_vol_threshold < stress_vol_threshold):
            raise ValueError(
                f"Expected 0 < low_vol_threshold ({low_vol_threshold}) < "
                f"stress_vol_threshold ({stress_vol_threshold})"
            )
        self.backend = backend
        self.low_vol_threshold = low_vol_threshold
        self.stress_vol_threshold = stress_vol_threshold
        self.stress_q90_threshold = stress_q90_threshold
        self.min_vol_floor = min_vol_floor
        self.random_state = random_state
        self.torch_epochs = torch_epochs

        self._har_models: dict[tuple[int, float], HistGradientBoostingRegressor] = {}
        self._torch_model: Any | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._is_fitted: bool = False

    def classify_regime(
        self,
        *,
        horizon_5d_q50: float,
        horizon_21d_q50: float,
        horizon_5d_q90: float,
    ) -> tuple[VolRegime, float]:
        """Map multi-horizon volatility quantiles to regime label and exposure throttle."""
        peak_med = max(horizon_5d_q50, horizon_21d_q50)
        if peak_med >= self.stress_vol_threshold or horizon_5d_q90 >= self.stress_q90_threshold:
            return "STRESS", REGIME_THROTTLES["STRESS"]
        if peak_med <= self.low_vol_threshold:
            return "LOW_VOL", REGIME_THROTTLES["LOW_VOL"]
        return "NORMAL", REGIME_THROTTLES["NORMAL"]

    def _fit_torch_head(self, x_train: np.ndarray, y_matrix: np.ndarray) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from torch import nn  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "TemporalVolForecaster(backend='torch') requires optional dependency `torch`. "
                "Install with `uv sync --extra dl` or use `backend='har_quantile'`."
            ) from exc

        torch.manual_seed(self.random_state)
        mean = x_train.mean(axis=0)
        std = np.where(x_train.std(axis=0) > 1e-8, x_train.std(axis=0), 1.0)
        self._feat_mean = mean
        self._feat_std = std
        x_norm = ((x_train - mean) / std).astype(np.float32)

        in_dim = x_norm.shape[1]
        out_dim = len(HORIZONS) * len(QUANTILES)
        model = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, out_dim),
            nn.Softplus(),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        q_tensor = torch.tensor(
            [q for _ in HORIZONS for q in QUANTILES], dtype=torch.float32
        ).unsqueeze(0)

        x_t = torch.from_numpy(x_norm)
        y_rep = np.repeat(y_matrix.astype(np.float32), len(QUANTILES), axis=1)
        y_t = torch.from_numpy(y_rep)

        model.train()
        for _ in range(self.torch_epochs):
            optimizer.zero_grad()
            preds = model(x_t) + self.min_vol_floor
            diff = y_t - preds
            pinball = torch.maximum(q_tensor * diff, (q_tensor - 1.0) * diff).mean()
            pinball.backward()
            optimizer.step()

        model.eval()
        self._torch_model = model

    def fit(
        self,
        prices_df: pl.DataFrame,
        *,
        price_col: str = "closeadj",
        date_col: str = "date",
        as_of_date: date | datetime | str | None = None,
    ) -> TemporalVolForecaster:
        """Fit multi-horizon quantile volatility models strictly using data `<= as_of_date`."""
        df = _filter_prices_pit(prices_df, as_of_date=as_of_date, date_col=date_col)
        col = price_col if price_col in df.columns else "close"
        close = df[col].to_numpy().astype(np.float64)

        warmup = 21
        max_h = max(HORIZONS)
        if len(close) < warmup + max_h + 30:
            raise ValueError(
                f"Need at least {warmup + max_h + 30} daily observations to fit "
                f"TemporalVolForecaster; got {len(close)}."
            )

        feats, ret = _compute_causal_vol_features(close)
        targets = {h: _forward_realized_vol(ret, h) for h in HORIZONS}

        valid_end = len(close) - max_h
        x_train = feats[warmup:valid_end]

        if self.backend == "torch":
            y_mat = np.column_stack([targets[h][warmup:valid_end] for h in HORIZONS])
            self._fit_torch_head(x_train, y_mat)
            self._is_fitted = True
            return self

        self._har_models.clear()
        for h in HORIZONS:
            y_h = targets[h][warmup:valid_end]
            for q in QUANTILES:
                reg = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=15,
                    l2_regularization=1.0,
                    random_state=self.random_state,
                )
                reg.fit(x_train, y_h)
                self._har_models[(h, q)] = reg

        self._is_fitted = True
        return self

    def _predict_raw_quantiles(self, feats: np.ndarray) -> dict[int, np.ndarray]:
        """Return raw `(N, 3)` quantile predictions for each horizon with monotonicity enforced."""
        if not self._is_fitted:
            raise RuntimeError("TemporalVolForecaster must be fitted before calling predict().")

        raw: dict[int, np.ndarray] = {}
        if self.backend == "torch":
            import torch  # type: ignore[import-not-found]

            assert self._torch_model is not None
            assert self._feat_mean is not None and self._feat_std is not None
            x_norm = ((feats - self._feat_mean) / self._feat_std).astype(np.float32)
            with torch.no_grad():
                out = (self._torch_model(torch.from_numpy(x_norm)) + self.min_vol_floor).numpy()
            for idx, h in enumerate(HORIZONS):
                block = out[:, idx * 3 : (idx + 1) * 3]
                raw[h] = np.sort(np.maximum(block, self.min_vol_floor), axis=1)
            return raw

        for h in HORIZONS:
            preds = np.column_stack(
                [self._har_models[(h, q)].predict(feats) for q in QUANTILES]
            )
            # Rearrangement guarantees strict q10 <= q50 <= q90 without quantile crossing
            raw[h] = np.sort(np.maximum(preds, self.min_vol_floor), axis=1)
        return raw

    def predict(
        self,
        prices_df: pl.DataFrame,
        *,
        as_of_date: date | datetime | str | None = None,
        price_col: str = "closeadj",
        date_col: str = "date",
    ) -> pl.DataFrame:
        """Predict daily multi-horizon volatility quantiles and regime throttles strictly PIT."""
        df = _filter_prices_pit(prices_df, as_of_date=as_of_date, date_col=date_col)
        if df.is_empty():
            return pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "horizon_5d_q10": pl.Float64,
                    "horizon_5d_q50": pl.Float64,
                    "horizon_5d_q90": pl.Float64,
                    "horizon_21d_q10": pl.Float64,
                    "horizon_21d_q50": pl.Float64,
                    "horizon_21d_q90": pl.Float64,
                    "regime": pl.String,
                    "exposure_throttle": pl.Float64,
                }
            )

        col = price_col if price_col in df.columns else "close"
        close = df[col].to_numpy().astype(np.float64)
        feats, _ = _compute_causal_vol_features(close)
        q_preds = self._predict_raw_quantiles(feats)

        q5 = q_preds[5]
        q21 = q_preds[21]
        regimes: list[str] = []
        throttles: list[float] = []
        for i in range(len(close)):
            reg, thr = self.classify_regime(
                horizon_5d_q50=float(q5[i, 1]),
                horizon_21d_q50=float(q21[i, 1]),
                horizon_5d_q90=float(q5[i, 2]),
            )
            regimes.append(reg)
            throttles.append(thr)

        return pl.DataFrame(
            {
                "date": df[date_col].cast(pl.Date),
                "horizon_5d_q10": q5[:, 0],
                "horizon_5d_q50": q5[:, 1],
                "horizon_5d_q90": q5[:, 2],
                "horizon_21d_q10": q21[:, 0],
                "horizon_21d_q50": q21[:, 1],
                "horizon_21d_q90": q21[:, 2],
                "regime": regimes,
                "exposure_throttle": throttles,
            }
        )

    def predict_latest(
        self,
        prices_df: pl.DataFrame,
        *,
        as_of_date: date | datetime | str | None = None,
        price_col: str = "closeadj",
        date_col: str = "date",
    ) -> VolForecast:
        """Return the latest `VolForecast` object as of `as_of_date`."""
        preds = self.predict(
            prices_df, as_of_date=as_of_date, price_col=price_col, date_col=date_col
        )
        if preds.is_empty():
            raise ValueError("Cannot produce VolForecast from an empty price series.")
        row = preds.row(-1, named=True)
        return VolForecast(**row)

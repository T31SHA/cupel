"""Walk-forward pooled cross-sectional LightGBM + XGBoost alpha ensemble (Phase 1)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from cupel.features.cross_sectional import TRADING_DAYS_PER_YEAR, get_feature_columns
from cupel.schemas import AlphaPrediction

SQRT_252 = math.sqrt(TRADING_DAYS_PER_YEAR)


@dataclass
class GBDTHyperparameters:
    """Regularized hyperparameters shared across LightGBM and XGBoost learners."""

    n_estimators: int = 100
    learning_rate: float = 0.03
    max_depth: int = 3
    num_leaves: int = 7
    min_child_samples: int = 150
    colsample_bytree: float = 0.6
    subsample: float = 0.75
    reg_alpha: float = 2.0
    reg_lambda: float = 15.0
    lgbm_weight: float = 0.5
    xgb_weight: float = 0.5
    random_state: int = 42
    n_jobs: int = 4


@dataclass
class WalkForwardGBDTEnsemble:
    """Pooled cross-sectional LightGBM + XGBoost ensemble with purged chronological walk-forward.

    Enforces:
      - Strictly chronological expanding or rolling training windows.
      - Purge gap >= `forward_horizon + 1` trading days so training labels `[t+1, t+1+H]`
        never overlap the OOS prediction window.
      - Optional sealed Vault OOS boundary (`vault_start_date`) to prevent research leakage.
      - Gain-based feature importance attribution aggregated across trained folds.
    """

    model_id: str = "gbdt_ensemble_v1"
    forward_horizon: int = 5
    params: GBDTHyperparameters = field(default_factory=GBDTHyperparameters)

    feature_cols_: list[str] = field(default_factory=list, init=False)
    lgbm_model_: lgb.LGBMRegressor | None = field(default=None, init=False)
    xgb_model_: xgb.XGBRegressor | None = field(default=None, init=False)
    _lgbm_gains: dict[str, float] = field(default_factory=dict, init=False)
    _xgb_gains: dict[str, float] = field(default_factory=dict, init=False)
    _n_folds_fitted: int = field(default=0, init=False)

    def _build_lgbm(self, seed_offset: int = 0) -> lgb.LGBMRegressor:
        p = self.params
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=p.n_estimators,
            learning_rate=p.learning_rate,
            max_depth=p.max_depth,
            num_leaves=min(p.num_leaves, 2**p.max_depth - 1),
            min_child_samples=p.min_child_samples,
            colsample_bytree=p.colsample_bytree,
            subsample=p.subsample,
            subsample_freq=1,
            reg_alpha=p.reg_alpha,
            reg_lambda=p.reg_lambda,
            random_state=p.random_state + seed_offset,
            n_jobs=p.n_jobs,
            verbose=-1,
            force_col_wise=True,
        )

    def _build_xgb(self, seed_offset: int = 0) -> xgb.XGBRegressor:
        p = self.params
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=p.n_estimators,
            learning_rate=p.learning_rate,
            max_depth=p.max_depth,
            min_child_weight=float(p.min_child_samples),
            colsample_bytree=p.colsample_bytree,
            subsample=p.subsample,
            reg_alpha=p.reg_alpha,
            reg_lambda=p.reg_lambda,
            tree_method="hist",
            random_state=p.random_state + seed_offset,
            n_jobs=p.n_jobs,
            verbosity=0,
        )

    @staticmethod
    def _extract_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
        return df.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy().astype(
            np.float64, copy=False
        )

    def _accumulate_gains(
        self,
        lgbm_model: lgb.LGBMRegressor | None,
        xgb_model: xgb.XGBRegressor | None,
        feature_cols: list[str],
    ) -> None:
        if lgbm_model is not None:
            raw = lgbm_model.booster_.feature_importance(importance_type="gain")
            total = float(np.sum(raw))
            if total > 0.0:
                for col, val in zip(feature_cols, raw, strict=True):
                    self._lgbm_gains[col] = self._lgbm_gains.get(col, 0.0) + float(val) / total

        if xgb_model is not None:
            booster = xgb_model.get_booster()
            score_map = booster.get_score(importance_type="gain")
            raw_vals = np.array(
                [float(score_map.get(f"f{idx}", 0.0)) for idx in range(len(feature_cols))],
                dtype=np.float64,
            )
            total = float(np.sum(raw_vals))
            if total > 0.0:
                for col, val in zip(feature_cols, raw_vals, strict=True):
                    self._xgb_gains[col] = self._xgb_gains.get(col, 0.0) + float(val) / total

        self._n_folds_fitted += 1

    def _fit_pair(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        feature_cols: list[str],
        *,
        seed_offset: int = 0,
    ) -> tuple[lgb.LGBMRegressor | None, xgb.XGBRegressor | None]:
        lgbm_model: lgb.LGBMRegressor | None = None
        xgb_model: xgb.XGBRegressor | None = None

        if self.params.lgbm_weight > 0.0:
            lgbm_model = self._build_lgbm(seed_offset=seed_offset)
            lgbm_model.fit(x_train, y_train)

        if self.params.xgb_weight > 0.0:
            xgb_model = self._build_xgb(seed_offset=seed_offset)
            xgb_model.fit(x_train, y_train)

        self._accumulate_gains(lgbm_model, xgb_model, feature_cols)
        return lgbm_model, xgb_model

    def _predict_pair(
        self,
        lgbm_model: lgb.LGBMRegressor | None,
        xgb_model: xgb.XGBRegressor | None,
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = x.shape[0]
        w_l = max(self.params.lgbm_weight, 0.0)
        w_x = max(self.params.xgb_weight, 0.0)
        w_sum = w_l + w_x
        if w_sum <= 0.0:
            raise ValueError("Sum of lgbm_weight and xgb_weight must be > 0.")

        pred_l = (
            np.asarray(lgbm_model.predict(x), dtype=np.float64)
            if lgbm_model is not None
            else np.zeros(n, dtype=np.float64)
        )
        pred_x = (
            np.asarray(xgb_model.predict(x), dtype=np.float64)
            if xgb_model is not None
            else np.zeros(n, dtype=np.float64)
        )
        blended = (w_l * pred_l + w_x * pred_x) / w_sum
        return pred_l, pred_x, blended

    def _format_predictions(
        self,
        meta_df: pl.DataFrame,
        pred_l: np.ndarray,
        pred_x: np.ndarray,
        blended: np.ndarray,
    ) -> pl.DataFrame:
        vol_series = (
            meta_df["vol_20d"].cast(pl.Float64).fill_nan(None)
            if "vol_20d" in meta_df.columns
            else pl.Series("vol_20d", np.full(meta_df.height, 0.20))
        )
        horizon_scale = math.sqrt(float(self.forward_horizon)) / SQRT_252

        out = meta_df.select(["date", "permaticker", "ticker", "sector"]).with_columns(
            [
                vol_series.alias("vol_20d"),
                pl.Series("lgbm_pred", pred_l, dtype=pl.Float64),
                pl.Series("xgb_pred", pred_x, dtype=pl.Float64),
                pl.Series("raw_pred", blended, dtype=pl.Float64),
            ]
        )

        # Fill missing vol_20d strictly cross-sectionally (per date) with 0.20 fallback
        out = out.with_columns(
            pl.col("vol_20d")
            .fill_null(pl.col("vol_20d").median().over("date"))
            .fill_null(0.20)
            .clip(0.0, None)
            .alias("vol_20d")
        )

        # Cross-sectional z-score per date for comparable alpha score + horizon expected return
        date_mean = pl.col("raw_pred").mean().over("date")
        date_std = pl.col("raw_pred").std().over("date")
        horizon_vol = (pl.col("vol_20d") * horizon_scale).clip(0.01, None)

        out = out.with_columns(
            [
                pl.when(date_std.is_not_null() & (date_std > 1e-12))
                .then((pl.col("raw_pred") - date_mean) / date_std)
                .otherwise(0.0)
                .cast(pl.Float64)
                .alias("score"),
                (pl.col("raw_pred") * horizon_vol).cast(pl.Float64).alias("expected_return"),
                pl.lit(self.model_id).alias("model_id"),
            ]
        )
        return out.select(
            [
                "date",
                "permaticker",
                "ticker",
                "sector",
                "vol_20d",
                "score",
                "expected_return",
                "lgbm_pred",
                "xgb_pred",
                "model_id",
            ]
        ).sort(["date", "permaticker"])

    def fit(
        self,
        train_df: pl.DataFrame,
        *,
        feature_cols: list[str] | None = None,
        target_col: str = "target",
    ) -> WalkForwardGBDTEnsemble:
        """Fit a single pooled LightGBM + XGBoost ensemble on `train_df`."""
        cols = list(feature_cols) if feature_cols is not None else get_feature_columns(train_df)
        if not cols:
            raise ValueError("No feature columns found in train_df.")

        valid_df = train_df.filter(
            pl.col(target_col).is_not_null() & pl.col(target_col).is_finite()
        )
        if valid_df.height < max(20, self.params.min_child_samples):
            raise ValueError(
                f"Insufficient valid training rows ({valid_df.height}) to fit GBDT ensemble."
            )

        self.feature_cols_ = cols
        self._lgbm_gains = {}
        self._xgb_gains = {}
        self._n_folds_fitted = 0

        x_train = self._extract_matrix(valid_df, cols)
        y_train = valid_df[target_col].to_numpy().astype(np.float64, copy=False)
        self.lgbm_model_, self.xgb_model_ = self._fit_pair(x_train, y_train, cols, seed_offset=0)
        return self

    def predict_frame(self, features_df: pl.DataFrame) -> pl.DataFrame:
        """Predict cross-sectional alpha scores & expected returns as a Polars DataFrame."""
        if self.lgbm_model_ is None and self.xgb_model_ is None:
            raise RuntimeError("Model must be fitted before calling predict_frame.")
        if features_df.is_empty():
            return pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "permaticker": pl.Int64,
                    "ticker": pl.String,
                    "sector": pl.String,
                    "vol_20d": pl.Float64,
                    "score": pl.Float64,
                    "expected_return": pl.Float64,
                    "lgbm_pred": pl.Float64,
                    "xgb_pred": pl.Float64,
                    "model_id": pl.String,
                }
            )

        x = self._extract_matrix(features_df, self.feature_cols_)
        pred_l, pred_x, blended = self._predict_pair(self.lgbm_model_, self.xgb_model_, x)
        return self._format_predictions(features_df, pred_l, pred_x, blended)

    def predict_signals(self, features_df: pl.DataFrame) -> list[AlphaPrediction]:
        """Predict cross-sectional signals conforming to the frozen `AlphaPrediction` contract."""
        pred_df = self.predict_frame(features_df)
        return self.frame_to_signals(pred_df)

    @staticmethod
    def frame_to_signals(pred_df: pl.DataFrame) -> list[AlphaPrediction]:
        """Convert a Polars prediction frame into validated `AlphaPrediction` records."""
        return [
            AlphaPrediction(
                date=row["date"],
                permaticker=int(row["permaticker"]),
                ticker=str(row["ticker"]),
                score=float(row["score"]),
                expected_return=float(row["expected_return"]),
                vol_20d=max(float(row["vol_20d"]), 0.0),
                sector=str(row["sector"]),
                model_id=str(row["model_id"]),
            )
            for row in pred_df.iter_rows(named=True)
        ]

    def fit_predict_walk_forward(
        self,
        features_df: pl.DataFrame,
        *,
        feature_cols: list[str] | None = None,
        target_col: str = "target",
        min_train_days: int = 504,
        step_days: int = 126,
        rolling_window_days: int | None = None,
        purge_days: int | None = None,
        vault_start_date: date | None = None,
        include_vault: bool = False,
    ) -> pl.DataFrame:
        """Run expanding or rolling chronological walk-forward training with strict purge gap.

        Parameters
        ----------
        features_df:
            Output of `build_cross_sectional_features`.
        min_train_days:
            Minimum number of unique training dates before emitting OOS predictions.
        step_days:
            Number of unique OOS trading dates per retrain step.
        rolling_window_days:
            If None, use expanding window from the start; otherwise use a fixed trailing
            window of `rolling_window_days` trading dates.
        purge_days:
            Number of trading days excluded strictly before each OOS test block. Enforced
            to be at least `self.forward_horizon + 1` so labels `[t+1, t+1+H]` never leak.
        vault_start_date:
            Optional sealed Vault OOS cutoff date. When `include_vault=False`, all dates
            `>= vault_start_date` are strictly excluded from both training and prediction.
            When `include_vault=True`, walk-forward continues causally and tags rows with
            `is_vault = (date >= vault_start_date)`.
        """
        cols = list(feature_cols) if feature_cols is not None else get_feature_columns(features_df)
        if not cols:
            raise ValueError("No feature columns found in features_df.")

        effective_purge = max(
            purge_days if purge_days is not None else self.forward_horizon + 1,
            self.forward_horizon + 1,
        )

        work = features_df.sort(["date", "permaticker"])
        if vault_start_date is not None and not include_vault:
            work = work.filter(pl.col("date") < vault_start_date)

        unique_dates = work["date"].unique().sort().to_list()
        n_dates = len(unique_dates)
        if n_dates <= min_train_days + effective_purge:
            raise ValueError(
                f"Not enough unique dates ({n_dates}) for min_train_days={min_train_days} "
                f"and purge_days={effective_purge}."
            )

        self.feature_cols_ = cols
        self._lgbm_gains = {}
        self._xgb_gains = {}
        self._n_folds_fitted = 0

        pred_frames: list[pl.DataFrame] = []
        last_lgbm: lgb.LGBMRegressor | None = None
        last_xgb: xgb.XGBRegressor | None = None

        test_start_idx = min_train_days + effective_purge
        fold_idx = 0
        while test_start_idx < n_dates:
            test_end_idx = min(test_start_idx + step_days, n_dates)
            train_end_idx = test_start_idx - effective_purge  # exclusive upper bound
            train_start_idx = (
                max(0, train_end_idx - rolling_window_days)
                if rolling_window_days is not None
                else 0
            )

            train_min_d = unique_dates[train_start_idx]
            train_max_d = unique_dates[train_end_idx - 1]
            test_min_d = unique_dates[test_start_idx]
            test_max_d = unique_dates[test_end_idx - 1]

            train_slice = work.filter(
                (pl.col("date") >= train_min_d)
                & (pl.col("date") <= train_max_d)
                & pl.col(target_col).is_not_null()
                & pl.col(target_col).is_finite()
            )
            test_slice = work.filter(
                (pl.col("date") >= test_min_d) & (pl.col("date") <= test_max_d)
            )

            has_enough_train = train_slice.height >= max(20, self.params.min_child_samples)
            if has_enough_train and not test_slice.is_empty():
                x_tr = self._extract_matrix(train_slice, cols)
                y_tr = train_slice[target_col].to_numpy().astype(np.float64, copy=False)
                x_te = self._extract_matrix(test_slice, cols)

                lgbm_m, xgb_m = self._fit_pair(x_tr, y_tr, cols, seed_offset=fold_idx)
                pred_l, pred_x, blended = self._predict_pair(lgbm_m, xgb_m, x_te)
                pred_frames.append(self._format_predictions(test_slice, pred_l, pred_x, blended))
                last_lgbm, last_xgb = lgbm_m, xgb_m
                fold_idx += 1

            test_start_idx = test_end_idx

        self.lgbm_model_ = last_lgbm
        self.xgb_model_ = last_xgb

        if not pred_frames:
            raise RuntimeError("Walk-forward produced zero OOS predictions.")

        result = pl.concat(pred_frames, how="vertical").sort(["date", "permaticker"])
        if vault_start_date is not None:
            result = result.with_columns(
                (pl.col("date") >= vault_start_date).alias("is_vault")
            )
        return result

    def evaluate_vault(
        self,
        features_df: pl.DataFrame,
        vault_start_date: date,
        *,
        feature_cols: list[str] | None = None,
        target_col: str = "target",
        purge_days: int | None = None,
    ) -> pl.DataFrame:
        """Fit once strictly before `vault_start_date` (with purge gap) and predict sealed Vault."""
        cols = list(feature_cols) if feature_cols is not None else get_feature_columns(features_df)
        effective_purge = max(
            purge_days if purge_days is not None else self.forward_horizon + 1,
            self.forward_horizon + 1,
        )

        pre_vault = features_df.filter(pl.col("date") < vault_start_date).sort("date")
        pre_dates = pre_vault["date"].unique().sort().to_list()
        if len(pre_dates) <= effective_purge:
            raise ValueError("Insufficient pre-vault history after applying purge gap.")

        train_cutoff = pre_dates[-1 - effective_purge]
        train_df = pre_vault.filter(pl.col("date") <= train_cutoff)
        vault_df = features_df.filter(pl.col("date") >= vault_start_date).sort(
            ["date", "permaticker"]
        )
        if vault_df.is_empty():
            raise ValueError(f"No observations on or after vault_start_date={vault_start_date}.")

        self.fit(train_df, feature_cols=cols, target_col=target_col)
        preds = self.predict_frame(vault_df)
        return preds.with_columns(pl.lit(True).alias("is_vault"))

    @property
    def feature_importances_(self) -> dict[str, float]:
        """Normalized ensemble gain importance per feature (sums to 1.0)."""
        if not self.feature_cols_ or self._n_folds_fitted == 0:
            return {}
        w_l = max(self.params.lgbm_weight, 0.0)
        w_x = max(self.params.xgb_weight, 0.0)
        w_sum = max(w_l + w_x, 1e-12)
        raw = {
            c: (
                w_l * self._lgbm_gains.get(c, 0.0) + w_x * self._xgb_gains.get(c, 0.0)
            )
            / (w_sum * self._n_folds_fitted)
            for c in self.feature_cols_
        }
        total = sum(raw.values())
        if total <= 0.0:
            return {c: 0.0 for c in self.feature_cols_}
        return {c: val / total for c, val in raw.items()}

    def get_feature_importance_df(self) -> pl.DataFrame:
        """Return gain-based feature importance attribution table sorted descending."""
        n = max(self._n_folds_fitted, 1)
        ens = self.feature_importances_
        rows = [
            {
                "feature": c,
                "lgbm_gain": self._lgbm_gains.get(c, 0.0) / n,
                "xgb_gain": self._xgb_gains.get(c, 0.0) / n,
                "ensemble_importance": ens.get(c, 0.0),
            }
            for c in self.feature_cols_
        ]
        if not rows:
            return pl.DataFrame(
                schema={
                    "feature": pl.String,
                    "lgbm_gain": pl.Float64,
                    "xgb_gain": pl.Float64,
                    "ensemble_importance": pl.Float64,
                }
            )
        return pl.DataFrame(rows).sort("ensemble_importance", descending=True)

"""Preprocessing, feature engineering, and pipeline estimators."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import CONGESTION_THRESHOLDS, DEFAULT_HORIZONS, FEATURES, RANDOM_SEED


def calculate_congestion(
    pcu: pd.Series | np.ndarray,
    capacity: pd.Series | np.ndarray,
    thresholds: dict[str, float] | None = None,
) -> np.ndarray:
    """Calculate categorical traffic congestion tier from daily PCU and hourly capacity.

    Low: v/c < 0.8
    Medium: 0.8 <= v/c < 1.5
    High: v/c >= 1.5
    """
    thresh = thresholds or CONGESTION_THRESHOLDS
    low_max = thresh["low_max"]
    med_max = thresh["medium_max"]

    pcu_arr = np.asarray(pcu, dtype=float)
    cap_arr = np.asarray(capacity, dtype=float)

    # hourly demand = pcu / 24
    ratio = (pcu_arr / 24.0) / np.maximum(cap_arr, 1.0)

    conditions = [ratio < low_max, (ratio >= low_max) & (ratio < med_max)]
    choices = ["low", "medium"]
    return np.select(conditions, choices, default="high")


class TrafficForecastingPipeline(BaseEstimator, RegressorMixin):
    """Production machine learning pipeline for multi-year traffic forecasting."""

    def __init__(
        self,
        model_type: str = "linear",
        features: list[str] | None = None,
        random_state: int = RANDOM_SEED,
    ):
        self.model_type = model_type.lower()
        self.features = features or list(FEATURES)
        self.random_state = random_state

        if "forest" in self.model_type:
            self.model = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=self.random_state
            )
        else:
            self.model = LinearRegression()

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> TrafficForecastingPipeline:
        """Fit estimator strictly on provided feature matrix X and target y."""
        features_in = [col for col in self.features if col in X.columns]
        X_mat = X[features_in].values
        y_vec = np.asarray(y, dtype=float)
        self.model.fit(X_mat, y_vec)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict non-negative future traffic volume in PCU per day."""
        features_in = [col for col in self.features if col in X.columns]
        X_mat = X[features_in].values
        raw_preds = self.model.predict(X_mat)
        return np.maximum(raw_preds, 0.0)

    def predict_congestion(self, X: pd.DataFrame) -> np.ndarray:
        """Predict PCU traffic and map to saturation congestion category."""
        preds = self.predict(X)
        capacity = X["capacity_limit"].values
        return calculate_congestion(preds, capacity)

    def get_feature_importances(self) -> dict[str, float]:
        """Compute relative feature importance scores for explainability."""
        if hasattr(self.model, "feature_importances_"):
            raw_imp = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            raw_imp = np.abs(self.model.coef_)
        else:
            raw_imp = np.ones(len(self.features))

        total = np.sum(raw_imp)
        if total > 0:
            norm_imp = raw_imp / total
        else:
            norm_imp = np.full(len(self.features), 1.0 / len(self.features))

        return {
            feat: round(float(val), 4) for feat, val in zip(self.features, norm_imp, strict=False)
        }

    def forecast_multi_year(
        self, df: pd.DataFrame, horizons: list[str] | None = None
    ) -> pd.DataFrame:
        """Generate multi-year recursive forecasts across all 21 monitoring stations."""
        labels = horizons or DEFAULT_HORIZONS
        current = df.groupby("stop_id").tail(1).copy()

        forecast = current[
            ["stop_id", "stop_name", "route_id", "capacity_limit", "aadt_pcu"]
        ].rename(columns={"aadt_pcu": "Current PCU (2024/25)"})

        for label in labels:
            current["years_ahead"] = 1
            pred_pcu = self.predict(current[self.features])
            current["aadt_pcu"] = pred_pcu
            forecast[f"PCU {label}"] = np.round(pred_pcu, 0)
            forecast[f"Congestion {label}"] = calculate_congestion(
                pred_pcu, current["capacity_limit"]
            )

        return forecast

    def save(self, path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        """Save pipeline weights and metadata JSON."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, save_path)

        meta = {
            "model_type": self.model_type,
            "features": self.features,
            "random_state": self.random_state,
            "saved_at": datetime.now(UTC).isoformat(),
            "feature_importances": self.get_feature_importances(),
        }
        if metadata:
            meta.update(metadata)

        # Write metadata to companion json file (e.g. model.json)
        json_path = save_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> tuple[TrafficForecastingPipeline, dict[str, Any]]:
        """Load pipeline from disk along with companion metadata JSON."""
        load_path = Path(path)
        pipeline = joblib.load(load_path)

        meta_path = load_path.with_suffix(".json")
        if not meta_path.exists():
            meta_path = load_path.with_name(f"{load_path.stem}_metadata.json")

        metadata: dict[str, Any] = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return pipeline, metadata

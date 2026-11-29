"""Test-set evaluation, slice analysis, and baseline comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.features import calculate_congestion


def evaluate_predictions(
    name: str,
    actual_pcu: pd.Series | np.ndarray,
    predicted_pcu: pd.Series | np.ndarray,
    capacity: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Calculate comprehensive regression metrics and class-imbalance aware classification metrics."""
    actual_pcu = np.asarray(actual_pcu, dtype=float)
    predicted_pcu = np.asarray(predicted_pcu, dtype=float)

    # 1. Regression Metrics
    mae = float(mean_absolute_error(actual_pcu, predicted_pcu))
    rmse = float(mean_squared_error(actual_pcu, predicted_pcu) ** 0.5)
    r2 = float(r2_score(actual_pcu, predicted_pcu))

    # 2. Congestion Classification Metrics
    actual_cong = calculate_congestion(actual_pcu, capacity)
    predicted_cong = calculate_congestion(predicted_pcu, capacity)

    labels = ["low", "medium", "high"]
    acc = float(accuracy_score(actual_cong, predicted_cong))
    macro_f1 = float(
        f1_score(actual_cong, predicted_cong, labels=labels, average="macro", zero_division=0)
    )
    macro_prec = float(
        precision_score(
            actual_cong, predicted_cong, labels=labels, average="macro", zero_division=0
        )
    )
    macro_rec = float(
        recall_score(actual_cong, predicted_cong, labels=labels, average="macro", zero_division=0)
    )

    return {
        "Model": name,
        "MAE": round(mae, 1),
        "RMSE": round(rmse, 1),
        "R2": round(r2, 3),
        "Accuracy": round(acc * 100, 1),
        "Macro F1": round(macro_f1, 3),
        "Macro Precision": round(macro_prec, 3),
        "Macro Recall": round(macro_rec, 3),
    }


def evaluate_route_slices(test_df: pd.DataFrame, model_pipeline: Any) -> pd.DataFrame:
    """Evaluate performance across road routes to diagnose spatial error slices."""
    records = []
    for route, grp in test_df.groupby("route_id"):
        if len(grp) < 2:
            continue
        preds = model_pipeline.predict(grp[model_pipeline.features])
        mae = float(mean_absolute_error(grp["next_pcu"], preds))
        records.append(
            {
                "route_id": route,
                "samples": len(grp),
                "MAE": round(mae, 1),
                "mean_pcu": round(float(grp["next_pcu"].mean()), 1),
            }
        )
    return pd.DataFrame(records)

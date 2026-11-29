"""Inference utility that loads the serialized model artifact and predicts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path when executed directly as `python src/predict.py`
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd

from src.config import MODEL_JOB_PATH
from src.features import TrafficForecastingPipeline, calculate_congestion

_LOADED_PIPELINE: TrafficForecastingPipeline | None = None
_LOADED_METADATA: dict[str, Any] | None = None


def get_pipeline(
    model_path: Path | str = MODEL_JOB_PATH,
) -> tuple[TrafficForecastingPipeline, dict[str, Any]]:
    """Cached loader for the production forecasting pipeline."""
    global _LOADED_PIPELINE, _LOADED_METADATA
    if _LOADED_PIPELINE is None:
        _LOADED_PIPELINE, _LOADED_METADATA = TrafficForecastingPipeline.load(model_path)
    return _LOADED_PIPELINE, _LOADED_METADATA or {}


def predict_traffic(
    aadt_pcu: float,
    years_ahead: int,
    capacity_limit: float,
    model_path: Path | str = MODEL_JOB_PATH,
) -> dict[str, Any]:
    """Predict traffic volume and congestion level for given parameters."""
    pipeline, _ = get_pipeline(model_path)
    input_df = pd.DataFrame(
        [
            {
                "aadt_pcu": float(aadt_pcu),
                "years_ahead": int(years_ahead),
                "capacity_limit": float(capacity_limit),
            }
        ]
    )

    pred_pcu = float(pipeline.predict(input_df)[0])
    cong_tier = str(calculate_congestion(pd.Series([pred_pcu]), pd.Series([capacity_limit]))[0])
    hourly_demand = round(pred_pcu / 24.0, 1)
    vc_ratio = round(hourly_demand / max(capacity_limit, 1.0), 2)

    return {
        "predicted_pcu": round(pred_pcu, 0),
        "predicted_demand_per_hour": hourly_demand,
        "volume_to_capacity_ratio": vc_ratio,
        "congestion_tier": cong_tier,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict Kathmandu Valley traffic and congestion.")
    parser.add_argument("--pcu", type=float, required=True, help="Current AADT in PCU/day")
    parser.add_argument("--years", type=int, default=1, help="Years ahead horizon (e.g. 1, 2, 3)")
    parser.add_argument(
        "--capacity", type=float, default=1500.0, help="Hourly capacity limit in PCU/hr"
    )
    args = parser.parse_args()

    result = predict_traffic(args.pcu, args.years, args.capacity)
    print("Traffic Forecast Result:")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

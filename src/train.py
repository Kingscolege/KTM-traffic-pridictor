"""Model training script with baseline evaluation and experiment tracking."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path when executed directly as `python src/train.py`
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json

import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_HORIZONS,
    EXPERIMENTS_JSON_PATH,
    FEATURES,
    FORECAST_CSV,
    MODEL_JOB_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from src.data import chronological_split, load_dataset, save_processed_splits
from src.evaluate import evaluate_predictions
from src.features import TrafficForecastingPipeline
from src.tracker import ExperimentTracker


def train_models():
    print("=" * 70)
    print("Kathmandu Valley Traffic Forecasting: Production Training Pipeline")
    print("=" * 70)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(log_path=EXPERIMENTS_JSON_PATH)

    # 1. Ingest and split data
    df = load_dataset()
    usable = df.dropna(subset=["next_pcu"]).copy()
    train_df, test_df = chronological_split(usable)

    print(f"Total paired survey records: {len(usable)}")
    print(f"Train split (pre-2021):      {len(train_df)} rows")
    print(f"Test split (2021 - 2022):    {len(test_df)} rows\n")

    # Persist processed splits to data/processed/
    save_processed_splits(train_df, test_df)

    results = []

    # 2. Evaluate Baseline: Persistence (No Change)
    baseline_metrics = evaluate_predictions(
        "Baseline (no change)",
        test_df["next_pcu"],
        test_df["aadt_pcu"],
        test_df["capacity_limit"],
    )
    results.append(baseline_metrics)
    tracker.log_run(
        model_name="Baseline (no change)",
        params={"strategy": "persistence", "forecast_rule": "next_pcu = current_pcu"},
        metrics=baseline_metrics,
        notes="Persistence baseline assumes flat volume across forecast horizon.",
    )

    # 3. Model Candidates
    candidates = [
        ("Linear Regression", "linear", {"fit_intercept": True}),
        (
            "Random Forest",
            "random_forest",
            {"n_estimators": 300, "min_samples_leaf": 2, "random_state": RANDOM_SEED},
        ),
    ]

    for name, model_type, params in candidates:
        pipe = TrafficForecastingPipeline(model_type=model_type, features=FEATURES)
        pipe.fit(train_df[FEATURES], train_df["next_pcu"])

        preds = pipe.predict(test_df[FEATURES])
        metrics = evaluate_predictions(name, test_df["next_pcu"], preds, test_df["capacity_limit"])
        results.append(metrics)

        run_id = tracker.log_run(
            model_name=name,
            params=params,
            metrics=metrics,
            artifacts=["models/model.joblib"],
            notes=f"Chronological split out-of-time evaluation on {FEATURES}",
        )
        print(
            f"Logged {name} [Run ID: {run_id}] -> MAE: {metrics['MAE']}, RMSE: {metrics['RMSE']}, R2: {metrics['R2']}"
        )

    # 4. Save Benchmark Summary
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    print("\nModel Benchmark Summary:")
    print(summary_df.to_string(index=False))

    # 5. Fit Production Pipeline on All Data & Save to models/
    prod_pipeline = TrafficForecastingPipeline(model_type="linear", features=FEATURES)
    prod_pipeline.fit(usable[FEATURES], usable["next_pcu"])

    metadata = {
        "model_type": "linear",
        "description": "Kathmandu Valley Production Traffic Forecast Pipeline",
        "features": FEATURES,
        "n_samples": len(usable),
        "target": "next_pcu",
        "benchmark_metrics": summary_df.to_dict(orient="records"),
        "institutional_decision": {
            "name": "FY 2026/27 Capital Infrastructure Prioritization",
            "owner": "Director General, Department of Roads (DoR)",
            "decision_point": "Pre-Budget Review Gateway (Baishakh/May 2026)",
        },
    }

    # Save to models/model.joblib & models/model.json
    prod_pipeline.save(MODEL_JOB_PATH, metadata=metadata)
    # Also save to artifacts/ for backward compatibility
    prod_pipeline.save(ARTIFACTS_DIR / "pipeline.joblib", metadata=metadata)

    # Save Random Forest model as alternative
    rf_pipeline = TrafficForecastingPipeline(model_type="random_forest", features=FEATURES)
    rf_pipeline.fit(usable[FEATURES], usable["next_pcu"])
    rf_pipeline.save(MODELS_DIR / "random_forest.joblib", metadata=metadata)
    rf_pipeline.save(ARTIFACTS_DIR / "random_forest.joblib", metadata=metadata)

    # 6. Generate Multi-Year Strategic Forecast
    forecast_df = prod_pipeline.forecast_multi_year(df, horizons=DEFAULT_HORIZONS)
    forecast_df.to_csv(FORECAST_CSV, index=False)
    forecast_df.to_csv(ARTIFACTS_DIR / "forecast.csv", index=False)
    print(f"\nGenerated 3-year forecast in {FORECAST_CSV}")

    # 7. Feature Importances
    importances = {
        "Linear Regression": prod_pipeline.get_feature_importances(),
        "Random Forest": rf_pipeline.get_feature_importances(),
    }
    with open(ARTIFACTS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(importances, f, indent=2)

    print(f"Saved model artifacts to {MODELS_DIR} and {ARTIFACTS_DIR}")


if __name__ == "__main__":
    train_models()

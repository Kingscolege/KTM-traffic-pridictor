"""Generates an Evidently AI data drift report on a simulated future traffic slice."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is in sys.path when executed directly
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import ARTIFACTS_DIR, CHRONOLOGICAL_SPLIT_YEAR, FEATURES
from src.data import load_dataset


def generate_drift_analysis(output_dir: Path | str = ARTIFACTS_DIR):
    """Run Evidently AI distribution tests comparing baseline surveys against simulated operational traffic."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    # Reference data: historical surveys (pre-2021)
    reference = df[df["year"] < CHRONOLOGICAL_SPLIT_YEAR][FEATURES].copy().reset_index(drop=True)

    # Simulated future operational slice: post-2021 data with drift
    latest = df[df["year"] >= CHRONOLOGICAL_SPLIT_YEAR].copy()
    np.random.seed(42)

    future_slice = latest[FEATURES].copy()
    future_slice["aadt_pcu"] = (
        future_slice["aadt_pcu"] * 1.18 + np.random.normal(0, 1500, len(future_slice))
    ).round(0)
    future_slice["years_ahead"] = np.random.choice([1, 2, 3], size=len(future_slice))
    future_slice = future_slice.reset_index(drop=True)

    # Run Evidently Report
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=future_slice)

    # Save HTML report
    html_path = out_path / "drift_report.html"
    snapshot.save_html(str(html_path))

    # Generate summary metrics
    report_dict = snapshot.dict()
    metrics = report_dict.get("metrics", [])

    summary = {
        "reference_records": len(reference),
        "current_records": len(future_slice),
        "dataset_drift_detected": False,
        "drift_share": 0.0,
        "features_drifted": [],
    }

    for m in metrics:
        res = m.get("result", {})
        if "dataset_drift" in res:
            summary["dataset_drift_detected"] = bool(res.get("dataset_drift", False))
            summary["drift_share"] = round(float(res.get("drift_share", 0.0)), 3)
            summary["number_of_drifted_columns"] = int(res.get("number_of_drifted_columns", 0))
            drift_by_col = res.get("drift_by_columns", {})
            for col, details in drift_by_col.items():
                if details.get("drift_detected", False):
                    summary["features_drifted"].append(
                        {
                            "column": col,
                            "stat_test": details.get("stat_test", "KS"),
                            "p_value": round(float(details.get("p_value", 0.0)), 5),
                        }
                    )

    summary_path = out_path / "drift_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    generate_drift_analysis()

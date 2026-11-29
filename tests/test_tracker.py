"""Tests for the experiment tracking module."""

import tempfile
from pathlib import Path

from src.tracker import ExperimentTracker


def test_tracker_log_run():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_file = Path(tmpdir) / "experiments.json"
        tracker = ExperimentTracker(log_path=tracking_file)

        run_id = tracker.log_run(
            model_name="Linear Regression",
            params={"fit_intercept": True},
            metrics={"MAE": 4929.6, "RMSE": 6366.8, "R2": 0.894},
            artifacts=["models/model.joblib"],
        )

        assert tracking_file.exists(), "Tracking log was not created"
        runs = tracker.get_runs()
        assert len(runs) == 1
        assert runs[0]["run_id"] == run_id
        assert runs[0]["model_name"] == "Linear Regression"
        assert runs[0]["metrics"]["MAE"] == 4929.6

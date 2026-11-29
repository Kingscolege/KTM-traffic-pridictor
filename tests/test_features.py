"""Tests for feature engineering, forecasting pipeline, and serialization."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import TrafficForecastingPipeline, calculate_congestion


def test_calculate_congestion():
    pcu = pd.Series([10000, 24000, 48000])
    cap = pd.Series([1000, 1000, 1000])
    levels = calculate_congestion(pcu, cap)
    assert list(levels) == ["low", "medium", "high"]


def test_pipeline_fit_predict():
    X = pd.DataFrame(
        {
            "aadt_pcu": [10000, 20000, 30000, 40000, 50000],
            "years_ahead": [1, 1, 2, 1, 2],
            "capacity_limit": [1000, 1500, 2000, 2500, 2500],
        }
    )
    y = pd.Series([11000, 21500, 32000, 42000, 53000])

    pipeline = TrafficForecastingPipeline(model_type="linear")
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert np.all(preds > 0), "Predicted negative traffic"


def test_pipeline_serialization():
    X = pd.DataFrame(
        {
            "aadt_pcu": [10000, 20000, 30000, 40000, 50000],
            "years_ahead": [1, 1, 2, 1, 2],
            "capacity_limit": [1000, 1500, 2000, 2500, 2500],
        }
    )
    y = pd.Series([11000, 21500, 32000, 42000, 53000])

    pipe = TrafficForecastingPipeline(model_type="linear")
    pipe.fit(X, y)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.joblib"
        meta_path = Path(tmpdir) / "model.json"

        pipe.save(model_path, metadata={"version": "1.0.0", "author": "test"})
        assert model_path.exists()
        assert meta_path.exists()

        loaded_pipe, meta = TrafficForecastingPipeline.load(model_path)
        assert meta["version"] == "1.0.0"
        preds = loaded_pipe.predict(X)
        assert len(preds) == len(X)

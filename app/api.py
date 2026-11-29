"""FastAPI serving layer for Kathmandu Valley traffic forecasting."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path when executed directly
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, FORECAST_CSV, MODEL_JOB_PATH
from src.predict import get_pipeline, predict_traffic

app = FastAPI(
    title="Kathmandu Valley Traffic Forecast API",
    description="Production REST API serving DoR traffic volume and congestion predictions.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    aadt_pcu: float = Field(..., gt=0, description="Current daily traffic volume in PCU/day")
    years_ahead: int = Field(1, ge=1, le=5, description="Forecast horizon in years")
    capacity_limit: float = Field(..., gt=0, description="Hourly road capacity limit in PCU/hr")


class PredictionResponse(BaseModel):
    predicted_pcu: float
    predicted_demand_per_hour: float
    volume_to_capacity_ratio: float
    congestion_tier: str


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint verifying model artifact availability."""
    if not MODEL_JOB_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found")
    _, metadata = get_pipeline(MODEL_JOB_PATH)
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": metadata.get("model_type", "unknown"),
        "n_samples": metadata.get("n_samples", 0),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> dict[str, Any]:
    """Predict future daily PCU traffic and congestion category."""
    if not MODEL_JOB_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found")
    return predict_traffic(
        aadt_pcu=req.aadt_pcu,
        years_ahead=req.years_ahead,
        capacity_limit=req.capacity_limit,
        model_path=MODEL_JOB_PATH,
    )


@app.get("/forecast")
def get_network_forecast() -> list[dict[str, Any]]:
    """Return 3-year strategic forecasts across all 21 DoR monitoring stations."""
    if not FORECAST_CSV.exists():
        raise HTTPException(status_code=404, detail="Forecast table not generated yet")
    df = pd.read_csv(FORECAST_CSV)
    return df.to_dict(orient="records")


@app.get("/metadata")
def get_model_metadata() -> dict[str, Any]:
    """Return pipeline metadata, features, and institutional governance details."""
    if not MODEL_JOB_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metadata not found")
    _, metadata = get_pipeline(MODEL_JOB_PATH)
    return metadata


@app.get("/metrics")
def get_benchmark_metrics() -> list[dict[str, Any]]:
    """Return out-of-time evaluation benchmark comparison table."""
    comp_path = ARTIFACTS_DIR / "model_comparison.csv"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark comparison not found")
    return pd.read_csv(comp_path).to_dict(orient="records")

"""Configuration constants, paths, random seeds, feature lists, and thresholds."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Data file paths
DEMAND_CSV = RAW_DATA_DIR / "dor_traffic_demand.csv"
STOPS_CSV = RAW_DATA_DIR / "dor_traffic_stops.csv"
TRAIN_CSV = PROCESSED_DATA_DIR / "train.csv"
TEST_CSV = PROCESSED_DATA_DIR / "test.csv"
FORECAST_CSV = PROCESSED_DATA_DIR / "forecast.csv"

# Model paths
MODEL_JOB_PATH = MODELS_DIR / "model.joblib"
MODEL_JSON_PATH = MODELS_DIR / "model.json"
EXPERIMENTS_JSON_PATH = ARTIFACTS_DIR / "experiments.json"

# Model Hyperparameters & Seeds
RANDOM_SEED = 42
FEATURES = ["aadt_pcu", "years_ahead", "capacity_limit"]
TARGET = "next_pcu"

# Evaluation & Splitting
CHRONOLOGICAL_SPLIT_YEAR = 2021
CONGESTION_THRESHOLDS = {
    "low_max": 0.8,
    "medium_max": 1.5,
}

# Forecasting defaults
DEFAULT_HORIZONS = ["2025/26", "2026/27", "2027/28"]

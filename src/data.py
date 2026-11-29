"""Data loading, cleaning, temporal pairing, and chronological splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    CHRONOLOGICAL_SPLIT_YEAR,
    DEMAND_CSV,
    PROCESSED_DATA_DIR,
    STOPS_CSV,
    TEST_CSV,
    TRAIN_CSV,
)


def load_raw_data(
    demand_path: Path | str = DEMAND_CSV, stops_path: Path | str = STOPS_CSV
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official Department of Roads CSV datasets from data/raw/."""
    demand = pd.read_csv(demand_path)
    stops = pd.read_csv(stops_path)
    return demand, stops


def clean_and_merge_data(demand: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """Clean column schemas, parse fiscal years, and merge station metadata."""
    demand_sub = demand[
        ["stop_id", "year", "aadt", "aadt_excluding_mc", "aadt_pcu", "demand"]
    ].copy()
    stops_sub = stops[
        ["stop_id", "stop_name", "route_id", "capacity_limit", "latitude", "longitude"]
    ].copy()

    df = demand_sub.merge(stops_sub, on="stop_id", how="inner")

    # Parse fiscal year string: '2011/12' -> 2011
    df["year"] = df["year"].astype(str).str[:4].astype(int)
    df = df.sort_values(["stop_id", "year"]).reset_index(drop=True)

    # Calculate temporal shift per station
    next_survey = df.groupby("stop_id")[["year", "aadt_pcu"]].shift(-1)
    df["years_ahead"] = next_survey["year"] - df["year"]
    df["next_pcu"] = next_survey["aadt_pcu"]

    return df


def load_dataset() -> pd.DataFrame:
    """Convenience helper to load and clean raw data end-to-end."""
    demand, stops = load_raw_data()
    return clean_and_merge_data(demand, stops)


def chronological_split(
    df: pd.DataFrame, split_year: int = CHRONOLOGICAL_SPLIT_YEAR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data strictly by fiscal year to avoid future lookahead leakage."""
    usable = df.dropna(subset=["next_pcu"]).copy()
    train = usable[usable["year"] < split_year].copy().reset_index(drop=True)
    test = usable[usable["year"] >= split_year].copy().reset_index(drop=True)
    return train, test


def save_processed_splits(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Persist train and test datasets into data/processed/."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)

"""Tests for data loading, schema validation, and chronological splitting."""

from src.config import DEMAND_CSV, STOPS_CSV
from src.data import chronological_split, load_dataset


def test_raw_files_exist():
    assert DEMAND_CSV.exists(), "data/raw/dor_traffic_demand.csv is missing"
    assert STOPS_CSV.exists(), "data/raw/dor_traffic_stops.csv is missing"


def test_data_integrity():
    df = load_dataset()
    assert len(df) == 210, f"Expected 210 merged rows, got {len(df)}"
    assert not df["aadt_pcu"].isna().any(), "Found nulls in aadt_pcu"
    assert not df["capacity_limit"].isna().any(), "Found nulls in capacity_limit"


def test_chronological_split():
    df = load_dataset()
    train, test = chronological_split(df)

    assert len(train) > 0, "Train split is empty"
    assert len(test) > 0, "Test split is empty"
    assert train["year"].max() < test["year"].min(), "Lookahead temporal leakage detected in split"

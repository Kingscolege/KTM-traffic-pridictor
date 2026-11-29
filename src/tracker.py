"""Traceable experiment tracking for Kathmandu Valley traffic forecasting."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import EXPERIMENTS_JSON_PATH


def get_git_commit() -> str:
    """Retrieve current git commit hash if running in a git repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


class ExperimentTracker:
    """Tracks training runs, hyperparameters, metrics, and artifact lineage."""

    def __init__(self, log_path: Path | str = EXPERIMENTS_JSON_PATH):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump([], f)

    def log_run(
        self,
        model_name: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        artifacts: list[str] | None = None,
        notes: str = "",
    ) -> str:
        """Record an experiment run to the tracking log and return its unique Run ID."""
        run_id = f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        record = {
            "run_id": run_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "git_commit": get_git_commit(),
            "model_name": model_name,
            "params": params,
            "metrics": metrics,
            "artifacts": artifacts or [],
            "notes": notes,
        }

        runs = self.get_runs()
        runs.append(record)

        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=2)

        return run_id

    def get_runs(self) -> list[dict[str, Any]]:
        """Return all logged experiment records."""
        if not self.log_path.exists():
            return []
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []

    def to_dataframe(self) -> pd.DataFrame:
        """Format tracked runs into a flat DataFrame for reporting and dashboards."""
        runs = self.get_runs()
        if not runs:
            return pd.DataFrame()

        rows = []
        for r in runs:
            row = {
                "Run ID": r.get("run_id"),
                "Timestamp": r.get("timestamp")[:19],
                "Model": r.get("model_name"),
                "Git Commit": r.get("git_commit"),
            }
            for k, v in r.get("metrics", {}).items():
                row[k] = v
            rows.append(row)

        return pd.DataFrame(rows)

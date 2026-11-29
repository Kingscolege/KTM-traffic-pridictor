# Operational Monitoring & Drift Runbook

This document defines the production monitoring, data drift detection, and incident response procedures for the Kathmandu Valley Traffic Forecasting Pipeline.

---

## 1. Monitoring Architecture & Health Checks

The serving system provides automated telemetry and health diagnostics:

- **Service Health Check:** `GET /health` on the FastAPI service (returns HTTP 200 with pipeline status and version).
- **Streamlit Health Check:** `GET /_stcore/health` verified by Docker container healthcheck daemon.
- **Drift Engine:** Automated statistical distribution tests powered by **Evidently AI** comparing production traffic slices against the pre-2021 training baseline.

---

## 2. Drift Detection Metrics & Thresholds

Data drift is computed across key arterial features:

| Metric | Target Column | Statistical Test | Alert Threshold | Action Required |
| :--- | :--- | :--- | :---: | :--- |
| **Volume Drift** | `aadt_pcu` | Kolmogorov-Smirnov (KS) | $p < 0.05$ | **Warning / Retrain:** Macroeconomic vehicle influx has shifted distribution. |
| **Capacity Drift** | `capacity_limit` | Population Stability Index (PSI) | $\text{PSI} > 0.20$ | **Infrastructure Alert:** Road widening or lane repurposing has occurred. |
| **Forecast Horizon Drift** | `years_ahead` | Wasserstein Distance | Distance $> 0.5$ | **Config Warning:** Long-range extrapolations exceed safe 3-year boundaries. |

---

## 3. Automated Drift Generation Runbook

To generate or refresh the interactive Evidently drift report:

```bash
# Execute the drift monitor script
uv run python -m src.drift_monitor
# Or run direct script:
uv run python src/drift_monitor.py
```

Outputs generated:
- `artifacts/drift_report.html` — Full interactive HTML dashboard visualizing feature distribution comparisons and statistical tests.
- `artifacts/drift_summary.json` — Machine-readable summary for dashboards and CI gates.

---

## 4. Operational Playbook: When Drift Is Triggered

```mermaid
flowchart TD
    Drift["Drift Detected\n(p < 0.05 or PSI > 0.20)"] --> Alert["1. Alert Dashboard & Logging\nMark status: 'DRIFT DETECTED'"]
    Alert --> Investigate["2. Audit Latest Survey Census\nVerify sensor calibrations and DoR count methodology"]
    Investigate --> Retrain["3. Execute Retraining Pipeline\nuv run python src/train.py"]
    Retrain --> Eval["4. Compare against Persistence Baseline\nEnsure new model beats baseline"]
    Eval --> Deploy["5. Promote new model.joblib to Production\nRebuild Docker container"]
```

1. **Acknowledge Alert:** Inspect the Evidently report in the Streamlit "🛡️ Data Drift Monitoring" tab or view `artifacts/drift_report.html`.
2. **Audit Incoming Survey Data:** Verify whether the shift is genuine growth (e.g. post-expansion Ring Road) or survey station relocation.
3. **Execute Retraining:** Run `uv run python src/train.py` to ingest the latest census year into the training corpus.
4. **Benchmark Verification:** Confirm the newly trained model beats the naive persistence baseline on the updated validation slice before deploying to production.

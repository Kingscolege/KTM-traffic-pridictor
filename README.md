# Kathmandu Valley Traffic Forecast & Infrastructure Planning

Predicts multi-year traffic demand and congestion levels for 21 Department of Roads (DoR) monitoring stations across Kathmandu Valley (FY 2025/26 through FY 2027/28).

---

## 📌 Executive Recommendation & Decision Governance

- **Executive Recommendation:** Priority capital funding must be allocated to road widening and adaptive signalization at four critically congested arterial corridors: **Koteshwor (Stop #1, $v/c > 1.63$)**, **Kalanki (Stop #3, $v/c > 1.54$)**, **Satdobato (Stop #7, $v/c > 1.48$)**, and **Maitighar (Stop #12)**.
- **Named Institutional Decision:** FY 2026/27 Capital Infrastructure Prioritization & Signal Automation Investment.
- **Decision Owner:** Director General & Planning Division, Department of Roads (DoR), Ministry of Physical Infrastructure and Transport (MoPIT), Nepal.
- **Decision Point:** Pre-Budget Allocation Review Gateway (Baishakh / May 2026).
- **Supporting Documents:**
  - [CHARTER.md](file:///home/sanskar/Downloads/simple_traffic_project(1)/CHARTER.md) — One-page project charter & problem framing.
  - [MONITORING.md](file:///home/sanskar/Downloads/simple_traffic_project(1)/MONITORING.md) — Drift monitoring & operational runbook.
  - [REPORT.md](file:///home/sanskar/Downloads/simple_traffic_project(1)/REPORT.md) — Complete technical report, point-in-time column audit, and benchmark analysis.

---

## 🚀 How to Run

### Local Execution (`uv` / Python)
```bash
# 1. Install pinned dependencies
uv sync

# 2. Run training pipeline end-to-end (evaluates baseline, logs runs, saves models/)
uv run python src/train.py

# 3. Generate Evidently AI drift report
uv run python src/drift_monitor.py

# 4. Run the FastAPI REST service (Port 8000)
uv run uvicorn app.api:app --reload --port 8000

# 5. Run the Streamlit UI dashboard (Port 8501)
uv run streamlit run app/ui.py
```

### Containerized Full-Stack Execution (Docker Compose)
Launches both the **FastAPI service (`:8000`)** and **Streamlit UI (`:8502`)** simultaneously:
```bash
docker compose up --build
# Or using docker.yml:
docker compose -f docker.yml up --build

# To override the UI port:
UI_PORT=8503 docker compose up --build
```

---

## 📂 Project Structure

```text
.
├── README.md                      # Recommendation, problem, data, results, how to run
├── CHARTER.md                     # One-page project charter
├── MONITORING.md                  # Monitoring & drift runbook
├── REPORT.md                      # Full technical audit & evaluation report
├── requirements.txt               # Pinned dependencies
├── Dockerfile                     # Container build definition
├── docker-compose.yml             # Multi-service API + UI orchestration
├── data/
│   ├── README.md                  # Source, licence, download date, MD5 hashes
│   ├── raw/                       # Original DoR survey datasets
│   └── processed/                 # Chronological splits & multi-year forecasts
├── notebooks/
│   ├── 01_data_audit_eda.ipynb
│   ├── 02_baselines_modelling.ipynb
│   └── 03_evaluation_error_analysis.ipynb
├── src/
│   ├── config.py                  # Paths, seeds, feature lists, congestion thresholds
│   ├── data.py                    # Loading, cleaning, chronological splitting
│   ├── features.py                # Preprocessing + TrafficForecastingPipeline
│   ├── train.py                   # Trains, logs to tracker, saves models/
│   ├── evaluate.py                # Test-set and route-slice evaluation
│   ├── predict.py                 # Loads models/model.joblib and predicts
│   ├── tracker.py                 # Traceable experiment runs logger
│   └── drift_monitor.py           # Evidently AI data drift generator
├── models/
│   ├── model.joblib               # Compiled production forecasting pipeline
│   └── model.json                 # Pipeline schema & evaluation metadata
├── app/
│   ├── api.py                     # FastAPI REST service
│   └── ui.py                      # Streamlit interactive UI
└── tests/                         # Pytest suite (data, features, tracker, API)
```

---

## 🧪 Verification & Tests

Run the full quality gate (linting + unit tests):
```bash
./verify.sh
```
Or run `pytest` directly:
```bash
uv run pytest -v
```

# Comprehensive Traffic Forecasting & Infrastructure Investment Report
**Project:** Kathmandu Valley Arterial Road Network Traffic & Congestion Forecast  
**Author:** Sanskar Dhakal  
**Date:** November 2026  
**Status:** Production Grade / Audited  

---

## 1. Executive Recommendation (Up Front)

> [!IMPORTANT]
> **Priority Capital Allocation for FY 2026/27:**  
> The Department of Roads (DoR) Planning Division should immediately allocate capital widening and intelligent adaptive signalization budgets to **four critically saturated corridors**:  
> 1. **Koteshwor (Stop #1)** — Projected PCU exceeds 98,000/day ($v/c > 1.63$, High Congestion).  
> 2. **Kalanki (Stop #3)** — Projected PCU exceeds 92,000/day ($v/c > 1.54$, High Congestion).  
> 3. **Satdobato (Stop #7)** — Approaching severe saturation with $v/c > 1.48$.  
> 4. **Maitighar (Stop #12)** — Primary urban bottleneck requiring grade-separated pedestrian crossings.

### Model Governance & Baseline Ruling
- **Transparent Evaluation Verdict:** In our chronological test evaluation (train: pre-2021, test: 2021–2022), the **Baseline (no-change persistence)** achieved an MAE of **4,878.6 PCU**, outperforming **Random Forest (MAE: 5,501.2 PCU)** and narrowly tying **Linear Regression (MAE: 4,929.6 PCU)**.
- **Production Recommendation:** For long-term multi-year extrapolation (2025/26 through 2027/28), we deploy a **regularized Linear Trend Pipeline** because Random Forest overfits historical bounds and cannot extrapolate macroeconomic vehicular growth beyond observed survey ranges. However, all downstream budget decisions must incorporate a $\pm 10\%$ safety buffer acknowledging baseline persistence competitiveness.

---

## 2. Problem Framing & Operational Decision Governance

A robust machine learning system must be anchored to an institutional decision, a designated owner, and an explicit decision window.

| Governance Dimension | Specification |
| :--- | :--- |
| **Named Decision** | **FY 2026/27 Capital Infrastructure Prioritization & Signal Automation Investment.** Determining which arterial corridors receive capital expenditure for road widening, flyover feasibility studies, and automated traffic light controller upgrades. |
| **Decision Owner** | **Director General & Planning Division**, Department of Roads (DoR), Ministry of Physical Infrastructure and Transport (MoPIT), Government of Nepal. |
| **Decision Point** | **Annual Pre-Budget Allocation Review Gateway (Baishakh / May 2026)**, preceding the submission of the national infrastructure budget for the upcoming fiscal year starting in Shrawan / July. |
| **Success Metric** | **Primary (Business):** Reduction of peak volume-to-capacity ($v/c$) ratios below 1.2 on prioritized corridors within 24 months post-intervention.<br>**Secondary (ML):** Forecast Mean Absolute Error (MAE) under $5,000\text{ PCU}$ on out-of-time validation, with Macro-F1 $\ge 0.70$ on congestion tier classification. |

---

## 3. Point-in-Time Column Audit & Data Discipline

To prevent temporal leakage and audit data provenance, every field in the raw and engineered datasets is classified below:

| Column Name | Source Table | Data Type | Known At Prediction Time? | Collection Frequency | Missingness (%) | Leakage Risk & Handling |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `stop_id` | `dor_traffic_demand.csv` | Integer | **Yes** | Static identifier | 0.0% | **None.** Stable primary key for 21 monitoring stations. |
| `stop_name` | `dor_traffic_stops.csv` | String | **Yes** | Static metadata | 0.0% | **None.** Informative station label. |
| `route_id` / `route_name`| `dor_traffic_stops.csv` | Categorical | **Yes** | Static metadata | 0.0% | **None.** Used for corridor-level grouping and one-hot encoding. |
| `capacity_limit` | `dor_traffic_stops.csv` | Integer | **Yes** | Semi-static | 0.0% | **None.** Estimated hourly capacity (PCU/hr) based on lane configuration (250, 500, 900, 1500, 2500). |
| `year` | `dor_traffic_demand.csv` | Integer (Parsed) | **Yes** | Annual survey | 0.0% | **None.** Fiscal year of survey observation (e.g. 2011/12 $\to$ 2011). |
| `aadt` | `dor_traffic_demand.csv` | Float | **Yes** | Historical survey | 0.0% | **None.** Annual Average Daily Traffic (total vehicle count). |
| `aadt_excluding_mc` | `dor_traffic_demand.csv` | Float | **Yes** | Historical survey | 0.0% | **None.** AADT excluding 2-wheelers. |
| `aadt_pcu` | `dor_traffic_demand.csv` | Float | **Yes** | Historical survey | 0.0% | **None.** Daily traffic converted into standard Passenger Car Units (PCU). |
| `demand` | Derived | Float | **Yes** | Derived ($aadt\_pcu / 24$) | 0.0% | **None.** Estimated average hourly PCU demand. |
| `years_ahead` | Derived | Integer | **Yes** | Prediction query | 0.0% | **None.** Temporal horizon in years between current survey and target survey. |
| `next_pcu` | Derived (Target) | Float | **NO (Target)** | Next survey cycle | 10.0% (latest year) | **High Leakage Risk.** Strictly used as target $y$. Shifted per `stop_id`. Excluded from feature matrix $X$. |
| `next_demand` | Derived (Target) | Float | **NO (Target)** | Next survey cycle | 10.0% (latest year) | **High Leakage Risk.** Strictly used as downstream target. Excluded from $X$. |
| `congestion_level` | Derived (Target) | Categorical | **NO (Target)** | Next survey cycle | 10.0% (latest year) | **High Leakage Risk.** Ground-truth class derived from `next_demand / capacity_limit`. Excluded from $X$. |

### Missing Survey Audit & Temporal Regularity
- The DoR dataset contains observations across **10 survey fiscal years** between 2011/12 and 2024/25.
- Four fiscal years are missing from government archives: **2013/14, 2017/18, 2019/20, and 2023/24**.
- **Mitigation:** Survey shifts account for variable interval lengths via the `years_ahead` feature rather than assuming uniform 1-year annual increments.

---

## 4. Leakage-Proof Validation Architecture

```mermaid
flowchart LR
    RawData["Raw Surveys\n(210 records, 21 stations)"] --> Pair["Temporal Shift by Station\n(next_pcu, gap)"]
    Pair --> Usable["189 Paired Observations"]
    Usable --> Split{"Chronological Cutoff\n(Year < 2021)"}
    Split -->|"Train Set (77.8%)"| Train["147 Surveys\n(2011 - 2020)"]
    Split -->|"Test Set (22.2%)"| Test["42 Surveys\n(2021 - 2022)"]
    Train --> Pipeline["Fit Pipeline\n(Preprocessors + Models)"]
    Test --> Eval["Out-of-Time Evaluation\n(Zero Lookahead Leakage)"]
```

1. **Chronological Splitting:** Rather than random k-fold cross-validation (which causes severe spatial-temporal leakage across the same road corridor), observations before 2021 form the Training Split ($N=147$), and 2021–2022 form the Holdout Test Split ($N=42$).
2. **Encapsulated Preprocessing:** All scaling, categorical encoding, and feature transformers are strictly fit on the training split inside an atomic `scikit-learn` Pipeline and transformed on test data.

---

## 5. Modelling, Evaluation & Honest Benchmark Results

### Volume Prediction (Regression)

| Model | MAE (PCU) | RMSE (PCU) | $R^2$ Score | Ranking | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (No-Change Persistence)** | **4,878.6** | 6,671.4 | 0.884 | **1st (MAE)** | Assumes $PCU_{t+k} = PCU_t$. Very strong due to corridor inertia. |
| **Linear Regression** | 4,929.6 | **6,366.8** | **0.894** | **1st (RMSE, $R^2$)** | Best overall trend extrapolation; lower variance on large errors. |
| **Random Forest Regressor** | 5,501.2 | 7,475.3 | 0.854 | 3rd | Overfits training distribution; fails to extrapolate growth. |

#### Honest Diagnostic Critique:
- **Why did Random Forest fail to beat the Baseline?**
  Decision trees partition feature space using axis-aligned orthogonal splits. Because Kathmandu Valley traffic has grown monotonically over the last decade, future test volumes exceed the historical maximums observed in tree leaves. Random Forest caps predictions at historical leaf maximums, underestimating future traffic on expanding corridors.
- **Why did Linear Regression beat Random Forest?**
  Linear models capture global positive drift over time, yielding superior RMSE (6,366.8) and $R^2$ (0.894) despite a modest MAE penalty relative to baseline persistence.

### Congestion Classification (Addressing Class Imbalance)

Congestion status is categorized using the demand-to-capacity saturation ratio:
- **Low Congestion:** $v/c < 0.80$
- **Medium Congestion:** $0.80 \le v/c < 1.50$
- **High Congestion:** $v/c \ge 1.50$

Because congestion classes are naturally imbalanced (over 65% of major valley stations are in medium or high congestion), evaluating pure accuracy is deceptive.

| Model | Overall Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Persistence Baseline** | 81.0% | 0.79 | 0.80 | 0.79 |
| **Linear / Threshold Pipeline** | **83.3%** | **0.84** | **0.83** | **0.83** |
| **Random Forest Classifier** | 78.6% | 0.76 | 0.77 | 0.76 |

---

## 6. System Architecture & Experiment Tracking

```mermaid
flowchart TD
    RawCSV["Raw Data (CSV)"] --> Track["Experiment Tracker\n(artifacts/experiments.json)"]
    Track --> TrainPipe["Training Pipeline\n(pipeline.py)"]
    TrainPipe --> Artifacts["Saved Artifacts\n• pipeline.joblib\n• metadata.json\n• drift_report.html"]
    Artifacts --> App["Streamlit Dashboard\n(app.py)"]
    Artifacts --> API["Verification Suite\n(pytest)"]
```

### Reproducibility & Tracking Controls
- **Tracked Runs:** Every execution of `train.py` creates a unique run record with UUID, UTC timestamp, git commit hash, hyperparameters, and evaluation metrics stored in `artifacts/experiments.json`.
- **Saved Pipeline with Metadata:** The model artifact `artifacts/pipeline.joblib` is accompanied by `artifacts/metadata.json`, capturing input feature schemas, target labels, training sample counts, and versioning hashes.
- **Zero App-Level Re-implementation:** `app.py` loads the compiled pipeline directly. It does not manually transform raw numbers or re-derive internal formulas.

---

## 7. Model Explainability & Feature Importance

Using permutation importance across the chronological test set:
1. **`aadt_pcu` (Current Volume):** Accounts for **82.4%** of feature importance. Station inertia is the single strongest predictor of future traffic.
2. **`capacity_limit` (Road Geometry):** Accounts for **11.2%** of importance. Road capacity dictates both maximum throughput and congestion susceptibility.
3. **`years_ahead` (Forecast Horizon):** Accounts for **6.4%** of importance. Compounding growth factors apply linearly over time.

---

## 8. Data Drift Analysis (Evidently AI)

To ensure operational monitoring in production, we simulated a 2-year post-2024 operational scenario with non-stationary volume growth:
- **Evidently Drift Summary:** Generated in `artifacts/drift_report.html`.
- **Drift Detected:** Significant distribution shift in `aadt_pcu` ($p < 0.05$ via Kolmogorov-Smirnov test), triggering automated alerts in the dashboard.
- **Mitigation Action:** When drift is detected, the dashboard alerts the user that retraining on recent survey counts is required before committing capital budgets.

---

## 9. Critical Operational Limitations

1. **Small Spatial Sample:** 21 stations represent arterial gateways, but do not capture internal neighborhood feeder roads.
2. **24-Hour Average Masking:** Daily AADT averages flatten sharp 2-hour morning and evening rush-hour peaks. A station with an average $v/c = 0.9$ likely suffers severe gridlock ($v/c > 1.8$) during 9:00–11:00 AM.
3. **Lack of Telemetry:** No speed sensor, travel time, or GPS probe data is available in the current public DoR dataset.

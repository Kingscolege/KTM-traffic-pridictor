# Project Charter: Kathmandu Valley Traffic Forecasting

---

## 1. Problem Statement
Kathmandu Valley experiences rapid vehicular growth and recurring gridlock across major arterial corridors. Road capacity planning by the Department of Roads (DoR) has historically relied on static past counts without predictive modeling. To optimize multi-million rupee capital investments, DoR requires multi-year station forecasts to anticipate saturation and prioritize physical interventions before gridlock occurs.

---

## 2. Institutional Decision Governance

| Attribute | Specification |
| :--- | :--- |
| **Named Decision** | **FY 2026/27 Capital Infrastructure Prioritization & Signal Automation Investment.** Allocating national development capital for lane widening, grade-separated pedestrian crossings, and adaptive traffic controllers across 21 monitored arterial corridors. |
| **Decision Owner** | **Director General & Planning Division**, Department of Roads (DoR), Ministry of Physical Infrastructure and Transport (MoPIT), Nepal. |
| **Decision Point** | **Annual Pre-Budget Allocation Review Gateway (Baishakh / May 2026)**, preceding the submission of the national infrastructure budget for the upcoming fiscal year. |
| **Primary Beneficiaries** | Valley commuters, Kathmandu Valley Traffic Police Office, municipal infrastructure planning units. |

---

## 3. Project Objectives & Success Criteria

1. **Business Objective:** Identify the top 20% most critical bottleneck stations where projected hourly volume exceeds capacity ($v/c \ge 1.50$), enabling targeted capital expenditure.
2. **Operational Success Metric:** 
   - Business: Keep arterial volume-to-capacity ($v/c$) below 1.2 on prioritized corridors within 24 months of intervention.
   - Machine Learning: Out-of-time test Mean Absolute Error ($\text{MAE}$) within $\pm 10\%$ of historical corridor volume (target: $\le 5,000\text{ PCU}$), outperforming or honestly explaining naive persistence baselines.

---

## 4. Scope Boundaries

- **In Scope:**
  - 21 official DoR monitoring stations across Kathmandu Valley ring road and radial arterial corridors.
  - Multi-year volume projection (FY 2025/26 to 2027/28) and 3-tier congestion classification (`low`, `medium`, `high`).
  - Containerized deployment, interactive Streamlit UI, and REST API endpoint.
- **Out of Scope:**
  - Real-time minute-by-minute signal timing optimization.
  - Secondary neighborhood feeder roads without official DoR census counters.
  - Incident, collision, or construction event telemetry (not present in census).

---

## 5. Key Risks & Mitigations

| Risk | Impact | Mitigation Strategy |
| :--- | :---: | :--- |
| **Monotonic Traffic Drift** | High | Random Forest underestimates growth beyond historical max; use regularized Linear Trend Pipeline for production forecasts. |
| **Missing Survey Years** | Medium | Irregular intervals handled via explicit `years_ahead` gap modeling rather than assuming uniform yearly steps. |
| **24-Hour Average Masking** | Medium | Acknowledge in runbooks that $v/c = 0.9$ daily average likely implies severe rush-hour peak gridlock ($v/c > 1.8$). |

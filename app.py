"""Streamlit dashboard. Run train.py first."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import ARTIFACT_DIR, FEATURES, load_data


def congestion(pcu, capacity):
    """Low: below 0.8, Medium: 0.8 to below 1.5, High: 1.5 or more."""
    ratio = pcu / 24 / capacity  # hourly demand / capacity
    return np.select([ratio < 0.8, ratio < 1.5], ["low", "medium"], "high")


def make_forecast(df, model):
    """Predict one year at a time, using each prediction for the next year."""
    current = df.groupby("stop_id").tail(1).copy()
    forecast = current[["stop_name", "capacity_limit", "aadt_pcu"]].rename(
        columns={"aadt_pcu": "PCU 2024/25"}
    )
    for label in ["2025/26", "2026/27", "2027/28"]:
        current["years_ahead"] = 1
        current["aadt_pcu"] = model.predict(current[FEATURES])
        forecast[f"PCU {label}"] = current["aadt_pcu"].round()
        forecast[f"Congestion {label}"] = congestion(
            current["aadt_pcu"], current["capacity_limit"]
        )
    return forecast


st.set_page_config(page_title="Kathmandu Traffic Forecast", layout="wide")
st.title("Kathmandu Valley Traffic Forecast")

if not (ARTIFACT_DIR / "model_comparison.csv").exists():
    st.error("No trained models found. Run `uv run python train.py` first.")
    st.stop()

df = load_data()
model_name = st.sidebar.selectbox("Model", ["Linear Regression", "Random Forest"])
model = joblib.load(ARTIFACT_DIR / (model_name.lower().replace(" ", "_") + ".joblib"))

st.header("Traffic trend")
station = st.selectbox("Station", sorted(df["stop_name"].unique()))
history = df[df["stop_name"] == station]
st.line_chart(
    history.assign(year=history["year"].astype(str)),
    x="year", y="aadt_pcu", y_label="PCU per day",
)

st.header("Model comparison")
st.dataframe(pd.read_csv(ARTIFACT_DIR / "model_comparison.csv"), hide_index=True)
st.caption("Lower MAE and RMSE are better. Higher R2 is better.")

st.header(f"Forecast: {model_name}")
forecast = make_forecast(df, model)
st.dataframe(forecast, hide_index=True)
st.download_button("Download CSV", forecast.to_csv(index=False), "forecast.csv")

st.caption(
    "Indicative only: 21 stations, missing survey years, and demand is a "
    "24-hour average. Errors can build up with each forecast year."
)

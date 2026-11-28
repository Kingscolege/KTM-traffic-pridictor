# Kathmandu Valley Traffic Forecast

Predicts traffic and congestion at 21 stations for 2026/27 and 2027/28.

## Run

```bash
uv run python train.py
uv run streamlit run app.py
```

## Files

- `eda.ipynb`: data checks and charts
- `train.py`: trains and saves the two models
- `app.py`: Streamlit dashboard
- `dor_traffic_demand.csv`: traffic counts by station and year
- `dor_traffic_stops.csv`: station names and capacity

## How it works

1. Join the two CSV files using `stop_id`.
2. Pair each survey with the same station's next survey.
3. Linear Regression and Random Forest predict the next traffic volume (PCU
   per day) from current volume, years ahead, and road capacity.
4. The app forecasts one year at a time: 2025/26, 2026/27, then 2027/28.
5. Congestion = (PCU / 24) / capacity: low below 0.8, medium below 1.5,
   otherwise high. These thresholds are project assumptions.

## Testing

The models train on surveys before 2021 and are tested on surveys from 2021 and
2022. The scores are compared with a baseline that assumes no change. After
testing, both models are retrained on all data and saved in `artifacts/`.

## Limitations

Few stations, missing survey years, no speed or delay data, and demand is a
24-hour average. The test set is small. Errors can build up with each forecast
year. Forecasts are indicative only.

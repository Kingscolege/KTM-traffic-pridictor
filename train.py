"""Train Linear Regression and Random Forest to predict traffic volume."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
FEATURES = ["aadt_pcu", "years_ahead", "capacity_limit"]


def load_data():
    demand = pd.read_csv(BASE_DIR / "dor_traffic_demand.csv")
    stops = pd.read_csv(BASE_DIR / "dor_traffic_stops.csv")
    df = demand[["stop_id", "year", "aadt_pcu"]].merge(
        stops[["stop_id", "stop_name", "capacity_limit"]], on="stop_id"
    )
    df["year"] = df["year"].str[:4].astype(int)  # "2011/12" -> 2011
    return df.sort_values(["stop_id", "year"]).reset_index(drop=True)


def build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42
        ),
    }


def score(name, actual, predicted):
    return {
        "Model": name,
        "MAE": round(mean_absolute_error(actual, predicted), 1),
        "RMSE": round(mean_squared_error(actual, predicted) ** 0.5, 1),
        "R2": round(r2_score(actual, predicted), 3),
    }


def main():
    # 1. Load the data
    train = pd.read_csv(BASE_DIR / "train.csv")
    test = pd.read_csv(BASE_DIR / "test.csv")
    data = pd.concat([train, test])
    ARTIFACT_DIR.mkdir(exist_ok=True)

    # 2. Baseline: guess that traffic stays the same
    results = [score("Baseline (no change)", test["next_pcu"], test["aadt_pcu"])]

    for name, model in build_models().items():
        # 3. Learn from training data, then check on test data
        model.fit(train[FEATURES], train["next_pcu"])
        guess = model.predict(test[FEATURES])
        results.append(score(name, test["next_pcu"], guess))

        # 4. Learn again from all data, then save for the app
        model.fit(data[FEATURES], data["next_pcu"])
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, ARTIFACT_DIR / filename)

    # 5. Save and show the scores
    results = pd.DataFrame(results)
    results.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
    print(results)


if __name__ == "__main__":
    main()
import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from lightgbm import LGBMRegressor

def generate_features(df):
    df = df.copy()
    df["YEAR"] = df["DATE"].dt.year
    df["MONTH"] = df["DATE"].dt.month
    df["LAG_TOTAL_1"] = df["TOTAL"].shift(1)
    df["LAG_TOTAL_2"] = df["TOTAL"].shift(2)
    df["LAG_TOTAL_3"] = df["TOTAL"].shift(3)
    df["ROLL_MEAN_3"] = df["TOTAL"].rolling(window=3).mean()
    df["ROLL_STD_3"] = df["TOTAL"].rolling(window=3).std()
    df["LAG_DIFF_1"] = df["TOTAL"].diff(1)
    df["LAG_RATIO_1"] = df["TOTAL"] / df["TOTAL"].shift(1)
    df = df.dropna()
    return df

def forecast_single(state: str, year: int, month: int, force_capping=True):
    state = state.upper().replace(" ", "_")
    model_path = os.path.join("models", f"{state}_model.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)

    # Load actual training data for this state
    data_path = "gst_final_ready_for_model.csv"
    df = pd.read_csv(data_path, parse_dates=["DATE"])
    df = df[df["STATE"].str.upper() == state.replace("_", " ")].copy()
    df.sort_values("DATE", inplace=True)
    df = df[["DATE", "TOTAL"]].copy()

    # Simulate future forecasting month-by-month
    forecast_start = datetime(year, month, 1)
    last_date = df["DATE"].max()
    if forecast_start <= last_date:
        raise ValueError("Target date must be after last known date in data")

    hist = df.copy()

    steps = (forecast_start.year - last_date.year) * 12 + (forecast_start.month - last_date.month)
    predictions = []

    for i in range(steps):
        df_feat = generate_features(hist)
        if df_feat.empty:
            raise ValueError("Insufficient data after feature generation")

        X = df_feat.iloc[[-1]].drop(columns=["DATE", "TOTAL"])
        y_pred = model.predict(X)[0]

        prev_val = hist["TOTAL"].iloc[-1]
        if force_capping:
            y_pred = max(y_pred, 0.7 * prev_val)
            y_pred = min(y_pred, 1.4 * prev_val)

        next_date = hist["DATE"].iloc[-1] + pd.DateOffset(months=1)
        hist = pd.concat([hist, pd.DataFrame({"DATE": [next_date], "TOTAL": [y_pred]})], ignore_index=True)

        if next_date.year == year and next_date.month == month:
            return round(y_pred, 2)

    raise ValueError("Target date not reached during forecasting")

import os
import joblib

def train_all_states(states=None):
    df = pd.read_csv("gst_final_ready_for_model.csv", parse_dates=["DATE"])

    if states is None:
        states = df["STATE"].unique()

    os.makedirs("models", exist_ok=True)
    summary = []

    for state in states:
        df_state = df[df["STATE"] == state].copy()
        df_state.sort_values("DATE", inplace=True)

        # Feature engineering
        df_feat = generate_features(df_state[["DATE", "TOTAL"]])
        if df_feat.empty:
            print(f"⚠️ Skipping {state} — not enough data.")
            continue

        X = df_feat.drop(columns=["DATE", "TOTAL"])
        y = df_feat["TOTAL"]

        model = LGBMRegressor(n_estimators=100)
        model.fit(X, y)

        path = f"models/{state.upper().replace(' ', '_')}_model.pkl"
        joblib.dump(model, path)

        pred = model.predict(X)
        mae = np.mean(np.abs(pred - y))
        r2 = model.score(X, y)

        print(f"✅ Trained: {state} | MAE={mae:.2f}, R2={r2:.3f}")
        summary.append({
            "STATE": state,
            "MAE": round(mae, 2),
            "R2": round(r2, 3),
            "MODEL_PATH": path
        })

    pd.DataFrame(summary).to_csv("model_training_summary.csv", index=False)
    print("✅ Saved model_training_summary.csv")

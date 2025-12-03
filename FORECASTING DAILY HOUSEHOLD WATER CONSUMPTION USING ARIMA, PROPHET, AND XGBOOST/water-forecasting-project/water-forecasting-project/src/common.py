import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("figures", exist_ok=True)

def load_features(path="data/processed/features.csv"):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    # keep the essential columns
    needed = {"date","total_daily_usage_litres","lag1","lag7","roll3","roll7","dayofweek","month","weekofyear"}
    cols = [c for c in df.columns if c in needed]
    return df[cols].dropna()

def chrono_split(df, test_ratio=0.2):
    n = len(df)
    split = int(n*(1-test_ratio))
    return df.iloc[:split].copy(), df.iloc[split:].copy()

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None))) * 100
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

def save_metrics(name, d):
    path = f"models/{name}_metrics.json"
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    print(f"✔ saved metrics -> {path}")

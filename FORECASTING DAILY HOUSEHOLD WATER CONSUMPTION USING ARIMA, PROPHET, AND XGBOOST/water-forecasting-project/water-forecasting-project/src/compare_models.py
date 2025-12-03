# src/compare_models.py
import os, json, pandas as pd

os.makedirs("models", exist_ok=True)

def read_metrics(path):
    if not os.path.exists(path): return None
    with open(path) as f: return json.load(f)

rows = []
for name, file in [
    ("Naive", "models/naive_metrics.json"),
    ("ARIMA", "models/arima_metrics.json"),
    ("Prophet", "models/prophet_metrics.json"),
    ("XGBoost", "models/xgboost_metrics.json"),
    ("XGBoostOpt", "models/xgboost_optimized_metrics.json"),
]:
    m = read_metrics(file)
    if m:
        rows.append({"Model": name, **m})

df = pd.DataFrame(rows)
df.to_csv("models/model_comparison.csv", index=False)
print(df if not df.empty else "No metrics found yet.")

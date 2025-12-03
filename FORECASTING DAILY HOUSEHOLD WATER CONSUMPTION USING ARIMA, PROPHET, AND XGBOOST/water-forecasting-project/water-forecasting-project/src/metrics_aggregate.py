import json, os, pandas as pd

models = ["naive", "arima", "prophet", "xgboost"]
rows = []
for m in models:
    path = f"models/{m}_metrics.json"
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        d["Model"] = m.capitalize()
        rows.append(d)

df = pd.DataFrame(rows)[["Model","MAE","RMSE","MAPE","R2"]]
df = df.sort_values("RMSE")
print(df.to_string(index=False))
df.to_csv("models/metrics_comparison.csv", index=False)
print("\n✔ saved -> models/metrics_comparison.csv")

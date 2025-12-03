import os, json, pandas as pd, matplotlib.pyplot as plt

os.makedirs("models", exist_ok=True)
models = ["naive", "arima", "prophet", "xgboost"]

rows = []
for m in models:
    path = f"models/{m}_metrics.json"
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        d["Model"] = m.capitalize()
        rows.append(d)
    else:
        print(f"⚠️ metrics missing for {m}")

if not rows:
    raise SystemExit("❌ No metrics files found in models/ folder")

df = pd.DataFrame(rows)[["Model","MAE","RMSE","MAPE","R2"]].sort_values("RMSE")
print("\n=== Model Comparison ===")
print(df.to_string(index=False))

# save table
df.to_csv("models/metrics_comparison.csv", index=False)
print("\n✔ saved -> models/metrics_comparison.csv")

# --- barplot by RMSE ---
plt.figure(figsize=(7,4))
plt.bar(df["Model"], df["RMSE"], color="skyblue")
plt.title("Model RMSE Comparison")
plt.ylabel("RMSE (Litres/day)")
plt.tight_layout()
plt.savefig("figures/model_rmse_comparison.png", dpi=200)
print("✔ saved figure -> figures/model_rmse_comparison.png")

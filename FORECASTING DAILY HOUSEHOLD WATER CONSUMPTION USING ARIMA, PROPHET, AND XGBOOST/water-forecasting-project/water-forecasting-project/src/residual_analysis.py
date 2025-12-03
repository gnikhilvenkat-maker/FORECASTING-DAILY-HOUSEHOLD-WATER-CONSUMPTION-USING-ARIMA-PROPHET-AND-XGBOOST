# src/residual_analysis.py
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).sort_values("date")
FEATS = ["lag1","lag7","roll3","roll7","dayofweek","month","weekofyear"]
df = df.dropna(subset=FEATS + ["total_daily_usage_litres"]).copy()
df["total_daily_usage_litres"] = df["total_daily_usage_litres"].clip(lower=0)

# same split as training
n = len(df); cut = int(n*0.8)
train, test = df.iloc[:cut], df.iloc[cut:]

# standardize using train stats
mu = train[FEATS].mean(); sd = train[FEATS].std().replace(0,1.0)
X_te = ((test[FEATS] - mu)/sd).astype("float32").values
y_true = test["total_daily_usage_litres"].values

model = joblib.load("models/xgboost_optimized.joblib")
pred_log = model.predict(X_te)
yhat = np.expm1(pred_log)

resid = y_true - yhat
test = test.assign(pred=yhat, resid=resid)

# Save CSV
test[["date","total_daily_usage_litres","pred","resid"]].to_csv("models/xgb_residuals.csv", index=False)

# Plots
plt.figure(figsize=(10,4))
plt.plot(test["date"], resid)
plt.axhline(0, color="k", lw=1)
plt.title("Residuals over time")
plt.tight_layout(); plt.savefig("figures/xgb_residuals_time.png", dpi=180)

plt.figure(figsize=(5,4))
plt.hist(resid, bins=40)
plt.title("Residuals distribution")
plt.tight_layout(); plt.savefig("figures/xgb_residuals_hist.png", dpi=180)

print("✔ Residuals saved and plots generated.")

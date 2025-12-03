# src/model_xgboost_optimized.py
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

os.makedirs("models", exist_ok=True)
os.makedirs("figures", exist_ok=True)

TARGET_RAW = "total_daily_usage_litres"
CANDIDATE_FEATS = ["lag1","lag7","roll3","roll7","dayofweek","month","weekofyear"]

def chrono_split(df, test_ratio=0.2):
    n = len(df); cut = int(n*(1-test_ratio))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred)**2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None))) * 100)
    ssr  = float(np.sum((y_true - y_pred)**2))
    sst  = float(np.sum((y_true - np.mean(y_true))**2))
    r2   = float(1 - ssr/np.clip(sst, 1e-12, None))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

def standardize(train, test, cols):
    mu = train[cols].mean()
    sd = train[cols].std().replace(0, 1.0)
    train_s = train.copy()
    test_s  = test.copy()
    train_s[cols] = (train[cols] - mu) / sd
    test_s[cols]  = (test[cols]  - mu) / sd
    return train_s, test_s

# ------------- load features -------------
df = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).sort_values("date")
FEATS = [c for c in CANDIDATE_FEATS if c in df.columns]
if not FEATS:
    raise SystemExit("❌ No features available.")

# clamp negatives; log1p transform target for stability
df[TARGET_RAW] = df[TARGET_RAW].clip(lower=0)
df["y_log"] = np.log1p(df[TARGET_RAW])

# drop NA created by lag/roll
df = df.dropna(subset=FEATS + ["y_log"]).copy()

# ------------- splits -------------
train, test = chrono_split(df, test_ratio=0.2)
Xtr_raw, Xte_raw = train[FEATS].copy(), test[FEATS].copy()
# standardize numeric inputs (helps some boosters)
train_std, test_std = standardize(train, test, FEATS)

X_tr = train_std[FEATS].astype("float32").values
y_tr = train["y_log"].astype("float32").values
X_te = test_std[FEATS].astype("float32").values
y_te = test["y_log"].astype("float32").values

# ------------- grid search w/ time series CV -------------
tscv = TimeSeriesSplit(n_splits=4)
base = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=800,
    random_state=42,
    n_jobs=-1,
    eval_metric="rmse",
)

param_grid = {
    "max_depth": [3, 5, 6],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "min_child_weight": [1, 3],
    "reg_alpha": [0.0, 0.1],
    "reg_lambda": [1.0, 2.0],
}

gcv = GridSearchCV(
    base, param_grid,
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    n_jobs=-1,
    verbose=0
)
gcv.fit(X_tr, y_tr)

best = gcv.best_estimator_
print("Best params:", gcv.best_params_)
print("Best CV score (neg RMSE):", gcv.best_score_)

# retrain on all training:
best.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

# predict and invert transform
pred_log = best.predict(X_te)
yhat = np.expm1(pred_log)
y_true = np.expm1(y_te)

# ------------- metrics + save -------------
# ---------- Save everything safely ----------
import json
import matplotlib.pyplot as plt

# Save metrics
m = metrics(y_true, yhat)
with open("models/xgboost_optimized_metrics.json", "w") as f:
    json.dump(m, f, indent=2)
print("✅ Saved metrics → models/xgboost_optimized_metrics.json")
print("XGBoost OPT metrics:", m)

# ✅ Save model booster as JSON (portable, no version issues)
booster = best.get_booster()
booster.save_model("models/xgboost_optimized.json")
print("✅ Saved booster → models/xgboost_optimized.json")

# Feature importance
gain = booster.get_score(importance_type="gain")
name_map = {f"f{i}": FEATS[i] for i in range(len(FEATS))}
imp = pd.Series({name_map.get(k, k): v for k, v in gain.items()}) \
    .reindex(FEATS).fillna(0).sort_values(ascending=False)
imp.to_csv("models/xgb_optimized_feature_importance.csv", header=["importance"])

# Forecast Plot
plt.figure(figsize=(10,4))
plt.plot(test["date"], y_true, label="Actual")
plt.plot(test["date"], yhat, label="XGBoost (Optimized)")
plt.title("XGBoost Optimized Forecast vs Actual")
plt.xlabel("Date"); plt.ylabel("Litres/day")
plt.legend(); plt.tight_layout()
plt.savefig("figures/xgb_optimized_forecast.png", dpi=180)
print("✅ Saved → figures/xgb_optimized_forecast.png")

# Importance Plot
plt.figure(figsize=(7,4))
imp.plot(kind="bar")
plt.title("XGBoost Optimized Feature Importance (Gain)")
plt.tight_layout()
plt.savefig("figures/xgb_optimized_feature_importance.png", dpi=180)
print("✅ Saved → figures/xgb_optimized_feature_importance.png")


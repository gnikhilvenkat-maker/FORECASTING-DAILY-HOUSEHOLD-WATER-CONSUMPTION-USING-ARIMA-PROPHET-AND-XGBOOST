import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)
os.makedirs("figures", exist_ok=True)
import pandas as pd

df = pd.read_csv("data/processed/features.csv")
print(df["total_daily_usage_litres"].describe())
print("Unique nonzero values:", (df["total_daily_usage_litres"] > 0).sum())

FEATURES_FILE = "data/processed/features.csv"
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
    mape = float(np.mean(np.abs((y_true - y_pred)/np.clip(np.abs(y_true),1e-9,None))) * 100)
    ssr  = np.sum((y_true - y_pred)**2)
    sst  = np.sum((y_true - np.mean(y_true))**2)
    r2   = float(1 - ssr/np.clip(sst,1e-12,None))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

def save_metrics(name, d):
    with open(f"models/{name}_metrics.json","w") as f:
        json.dump(d, f, indent=2)
    print(f"✔ saved metrics -> models/{name}_metrics.json")

# -------- load --------
df = pd.read_csv(FEATURES_FILE, parse_dates=["date"]).sort_values("date")
FEATS = [c for c in CANDIDATE_FEATS if c in df.columns]
need = ["date", TARGET_RAW] + FEATS
df = df[need].dropna().copy()

# drop near-constant features
std = df[FEATS].std(numeric_only=True)
FEATS = [f for f in FEATS if std.get(f,0) > 1e-6]
print("Training with features:", FEATS)

# cap only the extreme top to stabilise, but do NOT crush small positives
df[TARGET_RAW] = df[TARGET_RAW].clip(lower=0)
upper_cap = df[TARGET_RAW].quantile(0.999)   # 99.9% cap (gentle)
df[TARGET_RAW] = df[TARGET_RAW].clip(upper=upper_cap)

# ---- label smoothing BEFORE log ----
# tiny epsilon ensures non-zero gradient at the root
EPS = 0.1
df["y_log"] = np.log1p(df[TARGET_RAW] + EPS)   # invert later with expm1 - EPS
TARGET = "y_log"

# -------- split --------
train, test = chrono_split(df, test_ratio=0.2)
X_tr = train[FEATS].astype("float32").values
y_tr = train[TARGET].astype("float32").values
X_te = test[FEATS].astype("float32").values
y_te = test[TARGET].astype("float32").values

# ---- weights: focus on non-zero days
is_pos_tr = (train[TARGET_RAW] > 0).to_numpy()
pos_ratio = float(is_pos_tr.mean())
w_tr = np.where(is_pos_tr, 1.0, 0.2).astype("float32")  # down-weight zeros

print(f"Train rows: {len(train)} | % non-zero days: {pos_ratio*100:.2f}%")

# -------- model --------
model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=1000,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.5,
    gamma=0.0,
    min_child_weight=0.1,       # allow small leaves
    random_state=42,
    n_jobs=-1,
    eval_metric="rmse",
)

# NOTE: some xgboost builds don’t support early_stopping_rounds on .fit
model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_te, y_te)], verbose=False)

# sanity: ensure we actually split
booster = model.get_booster()
print("Trees built:", len(booster.get_dump()))
try:
    df_trees = booster.trees_to_dataframe()
    print(df_trees.head())
except Exception:
    pass

# -------- predict & invert --------
pred_log = model.predict(X_te)
pred = np.expm1(pred_log) - EPS
pred = np.clip(pred, 0, None)

truth = np.clip(np.expm1(y_te) - EPS, 0, None)

print("y_true stats (min/med/max):", float(truth.min()), float(np.median(truth)), float(truth.max()))
print("y_pred stats (min/med/max):", float(pred.min()),  float(np.median(pred)),  float(pred.max()))

met = metrics(truth, pred)
save_metrics("xgboost", met)
print("XGBOOST:", met)

# -------- plots (visual clip only) --------
plt.figure(figsize=(12,4))
plt.plot(test["date"], truth, label="Actual")
plt.plot(test["date"], pred,  label="XGBoost")
plt.title("XGBoost Forecast vs Actual")
plt.xlabel("Date"); plt.ylabel("Litres/day")
plt.ylim(0, np.quantile(truth, 0.995))
plt.legend(); plt.tight_layout()
plt.savefig("figures/xgb_forecast.png", dpi=180)

# robust feature importance
imp_maps = {
    "gain":       booster.get_score(importance_type="gain"),
    "weight":     booster.get_score(importance_type="weight"),
    "cover":      booster.get_score(importance_type="cover"),
    "total_gain": booster.get_score(importance_type="total_gain"),
    "total_cover":booster.get_score(importance_type="total_cover"),
}
chosen_key = max(imp_maps, key=lambda k: len(imp_maps[k])) if any(imp_maps.values()) else "gain"
chosen = imp_maps.get(chosen_key, {})
name_map = {f"f{i}": FEATS[i] for i in range(len(FEATS))}
series = pd.Series({name_map.get(k, k): v for k, v in chosen.items()}, dtype=float)
series = series.reindex(FEATS).fillna(0.0).sort_values(ascending=False)
series.to_csv("models/xgb_feature_importance.csv", header=["importance"])
plt.figure(figsize=(9,4))
series.plot(kind="bar")
plt.title(f"XGBoost Feature Importance ({chosen_key})")
plt.tight_layout()
plt.savefig("figures/xgb_feature_importance.png", dpi=180)

print("✔ saved figures and importances")

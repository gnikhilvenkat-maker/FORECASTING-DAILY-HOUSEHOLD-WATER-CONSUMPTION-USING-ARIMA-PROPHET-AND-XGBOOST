import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- try to import Prophet cleanly ---
try:
    from prophet import Prophet
except Exception as e:
    raise SystemExit(
        "❌ Prophet not available. Install it first:\n"
        "   pip install prophet\n"
        f"Import error: {e}"
    )

# --- utils (minimal to avoid version issues) ---
def chrono_split(df, test_ratio=0.2):
    n = len(df); cut = int(n*(1-test_ratio))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = np.mean(np.abs(y_true - y_pred))
    rmse = (np.mean((y_true - y_pred)**2)) ** 0.5
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None))) * 100
    ssr  = np.sum((y_true - y_pred)**2)
    sst  = np.sum((y_true - np.mean(y_true))**2)
    r2   = 1 - ssr/np.clip(sst, 1e-12, None)
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape), "R2": float(r2)}

def save_metrics(name, d):
    os.makedirs("models", exist_ok=True)
    with open(f"models/{name}_metrics.json","w") as f:
        json.dump(d, f, indent=2)
    print(f"✔ saved metrics -> models/{name}_metrics.json")

# --- load features ---
os.makedirs("figures", exist_ok=True)
df = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).sort_values("date")

# keep needed cols
need = ["date","total_daily_usage_litres","dayofweek","month","weekofyear"]
df = df[[c for c in need if c in df.columns]].dropna()

# Prophet format
df_p = df.rename(columns={"date":"ds", "total_daily_usage_litres":"y"})

# split
train, test = chrono_split(df_p, test_ratio=0.2)

# --- build model ---
m = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=True,
    daily_seasonality=False,
)
# add simple calendar regressors (numeric)
for reg in ["dayofweek","month","weekofyear"]:
    if reg in df_p.columns:
        m.add_regressor(reg)

# fit
m.fit(train)

# forecast on the test horizon with provided regressors
future = test[["ds"]].copy()
for reg in ["dayofweek","month","weekofyear"]:
    if reg in df_p.columns:
        future[reg] = test[reg].values

fcst = m.predict(future)
pred = fcst["yhat"].values
y_te = test["y"].values

# metrics
met = metrics(y_te, pred)
save_metrics("prophet", met)
print("PROPHET:", met)

# plots
plt.figure(figsize=(10,4))
plt.plot(test["ds"], y_te, label="Actual")
plt.plot(test["ds"], pred, label="Prophet")
plt.title("Prophet Forecast vs Actual")
plt.xlabel("Date"); plt.ylabel("Litres/day")
plt.legend(); plt.tight_layout()
plt.savefig("figures/prophet_forecast.png", dpi=180)

# optional components plot
try:
    m.plot_components(fcst)
    plt.tight_layout()
    plt.savefig("figures/prophet_components.png", dpi=180)
except Exception:
    pass

# src/model_arima.py (stable SARIMA with small search + guards)
from common import load_features, chrono_split, metrics, save_metrics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX

# ---------- Load & clean ----------
df = load_features()[["date","total_daily_usage_litres"]].copy()
df = df.dropna().copy()

# de-duplicate per day if needed (safety)
df = df.groupby("date", as_index=False)["total_daily_usage_litres"].sum()

# keep last N days to stabilise fit speed
N_HISTORY = 900  # adjust if you want more/less
if len(df) > N_HISTORY:
    df = df.iloc[-N_HISTORY:].copy()

# make sure target is clean float64 and finite
y = pd.to_numeric(df["total_daily_usage_litres"], errors="coerce").astype("float64")
mask = np.isfinite(y.values)
df = df.loc[mask].reset_index(drop=True)
y = df["total_daily_usage_litres"].astype("float64")

# optional: winsorise extremes for FITTING ONLY (keeps forecast reasonable)
y_fit = y.copy()
q_low, q_hi = y_fit.quantile([0.001, 0.999])
y_fit = y_fit.clip(q_low, q_hi)

# rebuild df with clipped y for fitting
df_fit = df.copy()
df_fit["y_fit"] = y_fit

# ---------- Split chronologically ----------
train, test = chrono_split(df_fit, test_ratio=0.2)
y_tr = train["y_fit"].values
y_te = test["y_fit"].values  # used for fitting metrics; we’ll also compute on raw after

# raw (unclipped) for final metrics
train_raw, test_raw = chrono_split(df, test_ratio=0.2)
y_te_raw = test_raw["total_daily_usage_litres"].values

# ---------- Minimal, robust order set ----------
# Avoid big grids; these are strong, sensible starters for weekly seasonality
candidates = [
    ((1,0,1), (1,0,0,7)),
    ((2,0,1), (1,0,0,7)),
    ((1,1,1), (1,0,0,7)),
    ((0,1,1), (1,0,0,7)),
]

best_aic = np.inf
best_res = None
best_cfg = None

for (order, s_order) in candidates:
    try:
        model = SARIMAX(
            y_tr,
            order=order,
            seasonal_order=s_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = model.fit(method="lbfgs", maxiter=150, disp=False)
        if res.aic < best_aic and np.isfinite(res.aic):
            best_aic = res.aic
            best_res = res
            best_cfg = (order, s_order)
    except Exception as e:
        # try a gentler fallback solver if lbfgs chokes
        try:
            res = model.fit(method="powell", maxiter=150, disp=False)
            if res.aic < best_aic and np.isfinite(res.aic):
                best_aic = res.aic
                best_res = res
                best_cfg = (order, s_order)
        except Exception:
            continue

if best_res is None:
    raise RuntimeError("SARIMA did not converge on any candidate order.")

print(f"Best SARIMA: order={best_cfg[0]}, seasonal={best_cfg[1]}, AIC={best_aic:.2f}")

# ---------- Forecast on test horizon ----------
n_fore = len(y_te)
pred_fit = best_res.forecast(steps=n_fore)  # forecast from clipped-fit model

# compute metrics on RAW test to be honest
from common import metrics, save_metrics
met = metrics(y_te_raw, pred_fit)
save_metrics("arima", met)
print("ARIMA (stable):", met)

# ---------- Plot ----------
plt.figure(figsize=(10,4))
plt.plot(test_raw["date"], y_te_raw, label="Actual")
plt.plot(test_raw["date"], pred_fit, label="SARIMA")
plt.title("SARIMA Forecast vs Actual (stable config)")
plt.xlabel("Date"); plt.ylabel("Litres/day")
plt.legend(); plt.tight_layout()
plt.savefig("figures/arima_forecast.png", dpi=180)

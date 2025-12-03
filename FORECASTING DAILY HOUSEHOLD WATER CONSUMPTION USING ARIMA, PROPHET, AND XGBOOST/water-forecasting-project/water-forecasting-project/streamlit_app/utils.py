# streamlit_app/utils.py
import os, json, joblib, pandas as pd, numpy as np
import xgboost as xgb

FEATS = ["lag1","lag7","roll3","roll7","dayofweek","month","weekofyear"]
TARGET = "total_daily_usage_litres"

def load_features():
    df = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).sort_values("date")
    df[TARGET] = df[TARGET].clip(lower=0)
    df = df.dropna(subset=FEATS + [TARGET]).copy()
    return df

def chrono_split(df, test_ratio=0.2):
    n = len(df); cut = int(n*(1-test_ratio))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()

def standardize(train, test):
    mu = train[FEATS].mean()
    sd = train[FEATS].std().replace(0,1.0)
    tr = train.copy(); te = test.copy()
    tr[FEATS] = (tr[FEATS]-mu)/sd
    te[FEATS] = (te[FEATS]-mu)/sd
    return tr, te, mu, sd

def load_metrics_table():
    p = "models/model_comparison.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    return pd.DataFrame(columns=["Model","MAE","RMSE","MAPE","R2"])

def load_model(path="models/xgboost_optimized.json"):
    import xgboost as xgb
    if not os.path.exists(path):
        return None
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def predict_last(model, df):
    # same split as training
    train, test = chrono_split(df, 0.2)
    tr, te, mu, sd = standardize(train, test)
    X_te = te[FEATS].astype("float32").values
    # model trained on log1p:
    dmatrix = xgb.DMatrix(X_te, feature_names=FEATS)
    pred_log = model.predict(dmatrix)
    yhat = np.expm1(pred_log)
    out = te[["date", TARGET]].copy()
    out["prediction"] = yhat
    return out

import pandas as pd
import os

INPUT_FILE = "data/processed/daily_totals.csv"
OUTPUT_FILE = "data/processed/features.csv"

def make_features():
    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date")

    # Time-based features
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    # Lag and rolling window features
    df["lag1"] = df["total_daily_usage_litres"].shift(1)
    df["lag7"] = df["total_daily_usage_litres"].shift(7)
    df["roll3"] = df["total_daily_usage_litres"].rolling(window=3).mean()
    df["roll7"] = df["total_daily_usage_litres"].rolling(window=7).mean()

    # Drop NaNs (from lags/rolls)
    df = df.dropna()

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Features saved to {OUTPUT_FILE} ({len(df)} rows, {len(df.columns)} columns)")

if __name__ == "__main__":
    make_features()

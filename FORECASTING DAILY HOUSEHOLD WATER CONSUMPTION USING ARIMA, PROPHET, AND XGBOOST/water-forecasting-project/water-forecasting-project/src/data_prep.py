import os, glob
import pandas as pd
import numpy as np

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "daily_totals.csv")

# --------------------------------------------------------
# Helper functions
# --------------------------------------------------------
def _read_flex(path: str) -> pd.DataFrame:
    """Try reading with multiple fallback formats."""
    for params in [
        {"sep": ",", "engine": "python"},
        {"sep": r"\s+", "engine": "python"},
        {"sep": r"\s+", "header": None, "engine": "python"},
        {"header": None, "engine": "python"}
    ]:
        try:
            df = pd.read_csv(path, **params)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    # last resort
    df = pd.read_csv(path, header=None, engine="python")
    if df.shape[1] == 1:
        s = df.iloc[:, 0].astype(str).str.strip()
        df = s.str.split(r"\s+", expand=True)
    return df


def _normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace('"', '').replace("'", "") for c in df.columns]
    return df


def _infer_columns(df: pd.DataFrame):
    """Heuristically find time / end / flow columns."""
    ncols = df.shape[1]
    cols = list(df.columns)
    lower = [c.lower() for c in cols]

    time_idx, end_idx, flow_idx = None, None, None

    if ncols == 2:
        return 0, None, 1
    if ncols == 3:
        return 0, 2, 1

    for i, c in enumerate(lower):
        if "time" in c and "end" not in c:
            time_idx = i
            break
    if time_idx is None:
        time_idx = 0

    for i, c in enumerate(lower):
        if "end" in c and "time" in c:
            end_idx = i
            break

    for i, c in enumerate(lower):
        if "flow" in c or "rate" in c:
            flow_idx = i
            break

    if flow_idx is None:
        numeric_candidates = []
        for i in range(ncols):
            if i == time_idx or i == end_idx:
                continue
            s = pd.to_numeric(df.iloc[:, i], errors="coerce")
            if s.notna().mean() > 0.6:
                numeric_candidates.append((i, s.notna().mean()))
        if numeric_candidates:
            numeric_candidates.sort(key=lambda x: x[1], reverse=True)
            flow_idx = numeric_candidates[0][0]

    return time_idx, end_idx, flow_idx

def _parse_datetime(series: pd.Series) -> pd.Series:
    """
    Parse numeric or string timestamps into proper datetime objects.
    Automatically detects if timestamps are in seconds or milliseconds.
    Filters out invalid 1970 dates.
    """
    s = pd.to_numeric(series, errors="coerce")

    # Handle numeric timestamps
    if s.notna().mean() > 0.6:
        # Detect scale (seconds vs milliseconds)
        median_val = s.dropna().median()

        if 1e11 < median_val < 1e13:
            # milliseconds (13 digits)
            dts = pd.to_datetime(s, unit="ms", errors="coerce", utc=True)
        elif 1e8 < median_val < 2e10:
            # seconds (10 digits)
            dts = pd.to_datetime(s, unit="s", errors="coerce", utc=True)
        else:
            dts = pd.to_datetime(s, errors="coerce", utc=True)

        # Drop any 1970-era misreads
        dts = dts.dt.tz_convert(None)
        dts.loc[dts.dt.year < 2000] = pd.NaT
        return dts

    # Handle normal date strings
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    dt = dt.dt.tz_convert(None)
    dt.loc[dt.dt.year < 2000] = pd.NaT
    return dt



# --------------------------------------------------------
# Main cleaning function
# --------------------------------------------------------
def load_and_clean(path: str) -> pd.DataFrame:
    raw = _read_flex(path)
    df = _normalize_headers(raw)

    print(f"\n▶ Processing: {os.path.basename(path)}")
    print("  raw shape:", raw.shape)
    print("  cols:", list(df.columns))

    time_idx, end_idx, flow_idx = _infer_columns(df)
    print(f"  chosen idx -> time:{time_idx}, end:{end_idx}, flow:{flow_idx}")

    if flow_idx is None:
        print("  ⚠️  Skipping (no flow-like column found).")
        return pd.DataFrame()

    dt = _parse_datetime(df.iloc[:, time_idx])
    if dt.isna().all():
        print("  ⚠️  Skipping (time column not parseable).")
        return pd.DataFrame()

    if end_idx is not None and end_idx < df.shape[1]:
        dt_end = _parse_datetime(df.iloc[:, end_idx])
        duration_sec = (dt_end - dt).dt.total_seconds().clip(lower=1)
    else:
        duration_sec = pd.Series(60.0, index=df.index)
    flow = pd.to_numeric(df.iloc[:, flow_idx], errors="coerce").fillna(0)

    # --- skip feeds with little or no real activity ---
    nonzero_count = (flow > 0).sum()
    nonzero_ratio = nonzero_count / len(flow)

    if nonzero_count < 100 or nonzero_ratio < 0.01:
        print(f"  ⚠️  Skipping (only {nonzero_count} non-zero values, ratio={nonzero_ratio:.4f})")
        return pd.DataFrame()

    # --- adaptive scaling ---
    if flow.max() <= 500:
        usage_litres = flow * (duration_sec / 60.0)
    elif flow.max() <= 10000:
        usage_litres = (flow / 100.0) * duration_sec
    else:
        usage_litres = (flow / flow.max()) * 1000.0

    usage_litres = usage_litres.clip(lower=0, upper=usage_litres.quantile(0.995))

    out = pd.DataFrame({"datetime": dt, "Usage": usage_litres}).dropna()
    if out.empty:
        print("  ⚠️  Skipping (no valid rows).")
        return pd.DataFrame()

    daily = (
        out.groupby(out["datetime"].dt.date)["Usage"]
           .sum()
           .reset_index()
           .rename(columns={"datetime": "date", "Usage": "daily_usage_litres"})
    )

    daily["date"] = pd.to_datetime(daily["date"])
    print(f"  ✓ Parsed {len(out)} events → {len(daily)} days")
    return daily


# --------------------------------------------------------
# Aggregator
# --------------------------------------------------------
def aggregate_daily():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
    if not files:
        print(f"❌ No CSV files found in {RAW_DIR}")
        return

    daily_list = []
    for f in files:
        try:
            d = load_and_clean(f)
            if not d.empty:
                daily_list.append(d)
        except Exception as e:
            print(f"  ❌ Error in {os.path.basename(f)}: {e}")

    if not daily_list:
        print("❌ No valid data parsed from any file.")
        return

    df = pd.concat(daily_list, ignore_index=True)
    df = df.groupby("date", as_index=False)["daily_usage_litres"].sum()

    idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(idx).fillna(0.0).rename_axis("date").reset_index()
    df.rename(columns={"daily_usage_litres": "total_daily_usage_litres"}, inplace=True)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Saved processed file → {OUTPUT_FILE}  ({len(df)} rows)")


# --------------------------------------------------------
if __name__ == "__main__":
    aggregate_daily()

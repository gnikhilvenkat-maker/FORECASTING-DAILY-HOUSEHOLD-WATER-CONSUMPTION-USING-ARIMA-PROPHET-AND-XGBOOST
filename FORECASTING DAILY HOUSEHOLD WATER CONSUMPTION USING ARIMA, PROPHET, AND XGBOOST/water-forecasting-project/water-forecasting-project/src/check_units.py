import pandas as pd, glob, os

RAW_DIR = "data/raw"

print("🔍 Checking raw flow magnitudes...\n")
for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv"))):
    df = pd.read_csv(path, nrows=2000)  # sample
    cols = [c for c in df.columns if "Flow" in c or "flow" in c or "rate" in c]
    if not cols:
        continue
    fcol = cols[0]
    s = pd.to_numeric(df[fcol], errors="coerce").dropna()
    if s.empty:
        continue
    print(f"{os.path.basename(path):35s}  min={s.min():>10.2f}  max={s.max():>10.2f}  median={s.median():>10.2f}")

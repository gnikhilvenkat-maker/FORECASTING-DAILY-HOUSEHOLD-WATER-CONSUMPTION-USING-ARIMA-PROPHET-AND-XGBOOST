from common import load_features, chrono_split, metrics, save_metrics
import matplotlib.pyplot as plt

df = load_features()
train, test = chrono_split(df)

y_train = train["total_daily_usage_litres"].values
y_test  = test["total_daily_usage_litres"].values

# naive: predict last observed value
pred = test["lag1"].values  # already aligned (yesterday)

m = metrics(y_test, pred)
save_metrics("naive", m)
print("NAIVE:", m)

# plot
plt.figure(figsize=(10,4))
plt.plot(test["date"], y_test, label="Actual")
plt.plot(test["date"], pred, label="Naïve (lag1)")
plt.title("Naïve Forecast vs Actual")
plt.xlabel("Date"); plt.ylabel("Litres/day")
plt.legend(); plt.tight_layout()
plt.savefig("figures/naive_forecast.png", dpi=180)

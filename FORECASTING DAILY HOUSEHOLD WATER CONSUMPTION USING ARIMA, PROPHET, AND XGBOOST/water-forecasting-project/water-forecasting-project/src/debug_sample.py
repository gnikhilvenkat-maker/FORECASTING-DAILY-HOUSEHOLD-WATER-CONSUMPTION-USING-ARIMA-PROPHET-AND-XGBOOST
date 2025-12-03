import pandas as pd

df = pd.read_csv("data/raw/feed_Kitchenfaucet.MYD.csv", nrows=20)
print(df.head())

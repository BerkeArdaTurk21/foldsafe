"""Clean (near miss): dated rows are cut at a fixed date, so the test set is the future."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("sales.csv", parse_dates=["date"])
df["month"] = df["date"].dt.month
features = ["store", "promo", "month"]

train = df[df["date"] < "2024-01-01"]
test = df[df["date"] >= "2024-01-01"]
model = RandomForestRegressor(random_state=0).fit(train[features], train["sales"])
print(model.score(test[features], test["sales"]))

"""Outliers are clipped at quantiles of all rows."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("taxi.csv")
low = df["distance"].quantile(0.01)  # foldsafe-expect: FS005
high = df["distance"].quantile(0.99)  # foldsafe-expect: FS005
df["distance"] = df["distance"].clip(low, high)
X_train, X_test, y_train, y_test = train_test_split(df[["distance", "hour"]], df["fare"])
print(RandomForestRegressor().fit(X_train, y_train).score(X_test, y_test))

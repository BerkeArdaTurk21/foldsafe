"""Leaky: inplace=True fills a column with the median of all rows before the split."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("houses.csv")
df["lot_size"].fillna(df["lot_size"].median(), inplace=True)  # foldsafe-expect: FS005

X_train, X_test, y_train, y_test = train_test_split(df[["lot_size", "rooms"]], df["price"])
print(RandomForestRegressor().fit(X_train, y_train).score(X_test, y_test))

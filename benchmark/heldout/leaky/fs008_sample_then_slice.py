"""Dated rows are shuffled with sample(frac=1) and cut by position."""

import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("weather.csv", parse_dates=["day"])
df = df.sample(frac=1, random_state=0)  # foldsafe-expect: FS008
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
model = LinearRegression().fit(train[["humidity", "pressure"]], train["temp"])
print(model.score(test[["humidity", "pressure"]], test["temp"]))

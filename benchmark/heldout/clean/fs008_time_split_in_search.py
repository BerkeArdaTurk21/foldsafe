"""Dated rows are tuned with TimeSeriesSplit and tested on the last year."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

df = pd.read_csv("demand.csv", parse_dates=["date"]).sort_values("date")
past, future = df[df["date"].dt.year < 2024], df[df["date"].dt.year == 2024]
cols = ["temp", "holiday"]
grid = {"max_depth": [4, 8]}
search = GridSearchCV(RandomForestRegressor(), grid, cv=TimeSeriesSplit(n_splits=4))
search.fit(past[cols], past["load"])
print(search.score(future[cols], future["load"]))

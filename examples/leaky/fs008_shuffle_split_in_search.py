"""Leaky (likely): rows are sorted by date, but the search validates on random rows."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, ShuffleSplit

df = pd.read_csv("bike_rentals.csv").sort_values("date")
X = df[["temperature", "wind", "holiday"]]
y = df["rentals"]

folds = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)  # foldsafe-expect: FS008
search = GridSearchCV(HistGradientBoostingRegressor(), {"max_depth": [3, 5, None]}, cv=folds)
search.fit(X, y)
print(search.best_params_)

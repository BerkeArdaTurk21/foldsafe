"""Leaky (optimistic): a tuning helper returns the search; its best CV score is the headline."""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tune(features, target):
    pipeline = make_pipeline(StandardScaler(), Ridge())
    grid = {"ridge__alpha": [0.1, 1, 10, 100]}
    return GridSearchCV(pipeline, grid, cv=5, scoring="r2").fit(features, target)


df = pd.read_csv("house_prices.csv")
search = tune(df.drop(columns="price"), df["price"])
print("Best alpha:", search.best_params_["ridge__alpha"])
print(f"Our model explains {search.best_score_:.0%} of the variance")  # foldsafe-expect: FS007

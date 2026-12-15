"""KNN imputation uses neighbours from every fold."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.model_selection import cross_validate

df = pd.read_csv("air_quality.csv")
y = df["pm25"].values
X = KNNImputer(n_neighbors=3).fit_transform(df.drop(columns="pm25"))
metrics = ["r2", "neg_mean_absolute_error"]
cv = cross_validate(RandomForestRegressor(), X, y, cv=5, scoring=metrics)  # foldsafe-expect: FS003
print(np.mean(cv["test_r2"]))

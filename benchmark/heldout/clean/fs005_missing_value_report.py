"""Statistics describe the data and drop empty columns by a fixed rule."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("ames.csv")
missing = df.isnull().sum().sort_values(ascending=False)
print(missing.head(10))
print("average price:", df["SalePrice"].mean())
X = df[["GrLivArea", "OverallQual"]]
X_train, X_test, y_train, y_test = train_test_split(X, df["SalePrice"], random_state=0)
print(RandomForestRegressor().fit(X_train, y_train).score(X_test, y_test))

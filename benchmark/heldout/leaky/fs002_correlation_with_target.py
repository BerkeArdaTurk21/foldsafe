"""Columns are kept by their correlation with the target on all rows."""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

df = pd.read_csv("housing.csv")
corr = df.corr()["price"].abs()  # foldsafe-expect: FS002
strong = corr[corr > 0.3].index.drop("price")
X = df[strong]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
print(Ridge().fit(X_train, y_train).score(X_test, y_test))

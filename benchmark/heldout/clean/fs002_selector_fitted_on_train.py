"""The selector sees training labels only."""

import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("housing.csv")
X_train, X_test, y_train, y_test = train_test_split(df.drop(columns="price"), df["price"])
rfe = RFE(LinearRegression(), n_features_to_select=6).fit(X_train, y_train)
model = LinearRegression().fit(rfe.transform(X_train), y_train)
print(model.score(rfe.transform(X_test), y_test))

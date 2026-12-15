"""A loop scales one column at a time on all rows."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("cars.csv")
for col in ["mileage", "engine", "power"]:
    df[col] = MinMaxScaler().fit_transform(df[[col]])  # foldsafe-expect: FS001

X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="price"), df["price"], random_state=7
)
print(LinearRegression().fit(X_train, y_train).score(X_test, y_test))

"""Missing values are filled in place with column means of all rows."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv("melb_data.csv")
df.fillna(df.mean(numeric_only=True), inplace=True)  # foldsafe-expect: FS005
X = df[["Rooms", "BuildingArea", "YearBuilt"]]
y = df["Price"]
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)
print(DecisionTreeRegressor().fit(train_X, train_y).score(val_X, val_y))

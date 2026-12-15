"""All columns go through a fitted ColumnTransformer before the split."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data = pd.read_csv("adult.csv")
target = data.pop("income")
numeric = ["age", "hours"]
categorical = ["workclass", "education"]
ct = ColumnTransformer([("num", StandardScaler(), numeric), ("cat", OneHotEncoder(), categorical)])
features = ct.fit_transform(data)  # foldsafe-expect: FS001
X_tr, X_te, y_tr, y_te = train_test_split(features, target, test_size=0.3, random_state=1)
clf = RandomForestClassifier().fit(X_tr, y_tr)
print(clf.score(X_te, y_te))

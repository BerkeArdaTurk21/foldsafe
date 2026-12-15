"""Numeric columns are replaced by their transformed version, then cross-validated."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import PowerTransformer

df = pd.read_csv("credit.csv")
num_cols = df.select_dtypes("number").columns.drop("default")
pt = PowerTransformer()
df[num_cols] = pt.fit_transform(df[num_cols])
X, y = df[num_cols], df["default"]
pred = cross_val_predict(LogisticRegression(), X, y, cv=5)  # foldsafe-expect: FS003
print(classification_report(y, pred))

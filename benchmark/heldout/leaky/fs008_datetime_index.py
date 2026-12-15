"""Hourly demand with a datetime index is split at random."""

import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

df = pd.read_csv("PJME_hourly.csv")
df = df.set_index("Datetime")
df.index = pd.to_datetime(df.index)
df["hour"] = df.index.hour
df["month"] = df.index.month
X_train, X_test, y_train, y_test = train_test_split(  # foldsafe-expect: FS008
    df[["hour", "month"]], df["PJME_MW"], test_size=0.2
)
reg = XGBRegressor().fit(X_train, y_train)
print(reg.score(X_test, y_test))

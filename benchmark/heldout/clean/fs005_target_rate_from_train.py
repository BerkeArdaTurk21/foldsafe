"""Group rates are computed on the training rows and mapped to the test rows."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("bookings.csv")
train, test = train_test_split(df, test_size=0.2, random_state=0)
train, test = train.copy(), test.copy()
rate = train.groupby("city")["cancelled"].mean()
overall = train["cancelled"].mean()
train["city_rate"] = train["city"].map(rate)
test["city_rate"] = test["city"].map(rate).fillna(overall)
model = LogisticRegression().fit(train[["city_rate"]], train["cancelled"])
print(model.score(test[["city_rate"]], test["cancelled"]))

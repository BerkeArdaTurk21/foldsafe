"""Train and test are joined only to get the same dummy columns."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = train.pop("Survived")
both = pd.get_dummies(pd.concat([train, test], keys=["train", "test"])[["Sex", "Embarked"]])
X, X_sub = both.loc["train"], both.loc["test"]
model = LogisticRegression().fit(X, y)
pd.Series(model.predict(X_sub)).to_csv("submission.csv")

"""The test file gets its own imputer fit."""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
cols = ["Age", "Fare"]
imp = SimpleImputer(strategy="median")
X = imp.fit_transform(train_df[cols])
X_sub = imp.fit_transform(test_df[cols])  # foldsafe-expect: FS004
model = GradientBoostingClassifier().fit(X, train_df["Survived"])
pd.DataFrame({"Survived": model.predict(X_sub)}).to_csv("submission.csv", index=False)

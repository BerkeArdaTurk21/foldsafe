"""Model-based selection sees every label before cross-validation."""

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

df = pd.read_csv("genes.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]
selector = SelectFromModel(ExtraTreesClassifier(n_estimators=50))
selector.fit(X, y)  # foldsafe-expect: FS002
X_small = selector.transform(X)
print(cross_val_score(LogisticRegression(), X_small, y, cv=10).mean())

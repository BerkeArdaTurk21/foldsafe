"""Leaky: SMOTETomek balances all rows, then a grid search cross-validates the balanced data.

Synthetic minority rows built from a validation row's neighbours sit in the training folds.
"""

import pandas as pd
from imblearn.combine import SMOTETomek
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

df = pd.read_csv("churn.csv")
X = df.drop(columns=["churned"])
y = df["churned"]

X_balanced, y_balanced = SMOTETomek(random_state=42).fit_resample(X, y)  # foldsafe-expect: FS006
search = GridSearchCV(GradientBoostingClassifier(), {"max_depth": [2, 3, 4]}, cv=5, scoring="f1")
search.fit(X_balanced, y_balanced)
print(search.best_params_)

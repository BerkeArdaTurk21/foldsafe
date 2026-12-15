"""A table of best CV scores is the final model comparison."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

df = pd.read_csv("heart.csv")
X, y = df.drop(columns="target"), df["target"]
candidates = [
    ("svm", SVC(), {"C": [1, 10, 100]}),
    ("forest", RandomForestClassifier(), {"n_estimators": [50, 100]}),
]
rows = []
for name, estimator, params in candidates:
    clf = GridSearchCV(estimator, params, cv=5)
    clf.fit(X, y)
    rows.append({"model": name, "accuracy": clf.best_score_})  # foldsafe-expect: FS007
print(pd.DataFrame(rows).sort_values("accuracy", ascending=False))

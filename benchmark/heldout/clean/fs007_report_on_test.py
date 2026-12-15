"""The search score is logged; the report uses the held-out rows."""

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

df = pd.read_csv("heart.csv")
X_train, X_test, y_train, y_test = train_test_split(df.drop(columns="target"), df["target"])
clf = GridSearchCV(SVC(), {"C": [1, 10], "kernel": ["rbf", "linear"]}, cv=5)
clf.fit(X_train, y_train)
print("cv:", clf.best_score_)
best_model = clf.best_estimator_
print("test:", accuracy_score(y_test, best_model.predict(X_test)))

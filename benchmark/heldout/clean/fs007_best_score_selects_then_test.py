"""Several searches compete on best_score_; the winner is graded once on the test rows."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv")
X = pd.get_dummies(df.drop(columns="y"))
X_train, X_test, y_train, y_test = train_test_split(X, df["y"], random_state=0)
searches = [
    GridSearchCV(LogisticRegression(), {"C": [0.1, 1]}).fit(X_train, y_train),
    GridSearchCV(DecisionTreeClassifier(), {"max_depth": [3, 6]}).fit(X_train, y_train),
]
winner = max(searches, key=lambda s: s.best_score_)
print(winner.best_params_, winner.score(X_test, y_test))

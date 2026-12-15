"""Clean (near miss): the tuning score is printed next to the held-out test score."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split

df = pd.read_csv("train.csv")
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

grid = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 20]}
search = RandomizedSearchCV(RandomForestClassifier(random_state=0), grid, n_iter=8, cv=5)
search.fit(X_train, y_train)

results = {"cv_accuracy": search.best_score_, "test_accuracy": search.score(X_test, y_test)}
print(results)

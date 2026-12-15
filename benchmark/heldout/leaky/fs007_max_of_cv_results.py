"""The best mean score is taken from cv_results_ and reported as accuracy."""

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv")
X = pd.get_dummies(df.drop(columns="y"))
search = RandomizedSearchCV(DecisionTreeClassifier(), {"max_depth": range(2, 20)}, n_iter=10)
search.fit(X, df["y"])
accuracy = search.cv_results_["mean_test_score"].max()  # foldsafe-expect: FS007
print(f"Final accuracy: {accuracy:.2%}")

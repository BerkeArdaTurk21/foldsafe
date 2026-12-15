"""Selection is a pipeline step tuned by the search."""

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("genes.csv")
X_train, X_test, y_train, y_test = train_test_split(df.iloc[:, :-1], df.iloc[:, -1])
pipe = Pipeline(
    [("select", SelectFromModel(ExtraTreesClassifier())), ("clf", LogisticRegression())]
)
gs = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10]}, cv=5).fit(X_train, y_train)
print(gs.best_score_, gs.score(X_test, y_test))

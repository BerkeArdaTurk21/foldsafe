"""SMOTE is a step of the imblearn pipeline that the search tunes."""

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("stroke.csv")
X_train, X_test, y_train, y_test = train_test_split(df.drop(columns="stroke"), df["stroke"])
pipe = ImbPipeline(
    [("scale", StandardScaler()), ("smote", SMOTE()), ("clf", LogisticRegression())]
)
grid = {"smote__k_neighbors": [3, 5, 7], "clf__C": [0.1, 1, 10]}
rs = RandomizedSearchCV(pipe, grid, n_iter=5, scoring="f1").fit(X_train, y_train)
print(classification_report(y_test, rs.predict(X_test)))

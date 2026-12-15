"""SelectKBest picks column names on all rows; the names subset the frame."""

import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("wine.csv")
X = df.drop(columns="quality")
y = df["quality"]
kbest = SelectKBest(mutual_info_classif, k=5).fit(X, y)  # foldsafe-expect: FS002
cols = X.columns[kbest.get_support()]
X_train, X_test, y_train, y_test = train_test_split(X[cols], y, stratify=y)
print(KNeighborsClassifier().fit(X_train, y_train).score(X_test, y_test))

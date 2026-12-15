"""ADASYN overwrites X and y before the split."""

import pandas as pd
from imblearn.over_sampling import ADASYN
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

df = pd.read_csv("churn.csv")
X = pd.get_dummies(df.drop(columns="Churn"))
y = (df["Churn"] == "Yes").astype(int)
X, y = ADASYN(random_state=1).fit_resample(X, y)  # foldsafe-expect: FS006
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
model = XGBClassifier()
model.fit(X_train, y_train)
print(f1_score(y_test, model.predict(X_test)))

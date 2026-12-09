"""Clean: a hand-written fold loop oversamples the training fold only."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv("fraud.csv")
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

scores = []
for train_idx, valid_idx in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
    X_fold, y_fold = SMOTE(random_state=0).fit_resample(X.iloc[train_idx], y.iloc[train_idx])
    model = RandomForestClassifier(random_state=0).fit(X_fold, y_fold)
    scores.append(f1_score(y.iloc[valid_idx], model.predict(X.iloc[valid_idx])))
print(np.mean(scores))

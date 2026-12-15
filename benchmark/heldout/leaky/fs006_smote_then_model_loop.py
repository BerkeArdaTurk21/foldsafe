"""SMOTE runs once on all rows; several models are then cross-validated."""

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

df = pd.read_csv("stroke.csv")
sm = SMOTE(sampling_strategy="minority")
X_sm, y_sm = sm.fit_resample(df.drop("stroke", axis=1), df["stroke"])  # foldsafe-expect: FS006
models = {"lr": LogisticRegression(), "rf": RandomForestClassifier()}
for name, model in models.items():
    kfold = StratifiedKFold(n_splits=10)
    scores = cross_val_score(model, X_sm, y_sm, cv=kfold)
    print(name, scores.mean(), scores.std())

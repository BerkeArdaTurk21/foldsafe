"""Mixed-type preprocessing lives in the cross-validated pipeline."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("adult.csv")
X, y = df.drop(columns="income"), df["income"]
prep = make_column_transformer(
    (SimpleImputer(), ["age", "hours"]),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["workclass"]),
)
model = make_pipeline(prep, HistGradientBoostingClassifier())
print(cross_validate(model, X, y, cv=5, scoring="f1_macro")["test_score"].mean())

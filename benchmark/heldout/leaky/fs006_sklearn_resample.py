"""The minority class is upsampled with sklearn.utils.resample before the split."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

df = pd.read_csv("fraud.csv")
majority = df[df["fraud"] == 0]
minority = df[df["fraud"] == 1]
upsampled = resample(minority, replace=True, n_samples=len(majority))  # foldsafe-expect: FS006
balanced = pd.concat([majority, upsampled])
X_train, X_test, y_train, y_test = train_test_split(
    balanced.drop(columns="fraud"), balanced["fraud"], test_size=0.2
)
print(DecisionTreeClassifier().fit(X_train, y_train).score(X_test, y_test))

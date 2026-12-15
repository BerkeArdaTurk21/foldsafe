"""The minority class is upsampled after the split, in the training part only."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

df = pd.read_csv("fraud.csv")
train, test = train_test_split(df, test_size=0.2, stratify=df["fraud"], random_state=0)
majority, minority = train[train["fraud"] == 0], train[train["fraud"] == 1]
minority = resample(minority, replace=True, n_samples=len(majority), random_state=0)
train = pd.concat([majority, minority])
model = DecisionTreeClassifier().fit(train.drop(columns="fraud"), train["fraud"])
print(model.score(test.drop(columns="fraud"), test["fraud"]))

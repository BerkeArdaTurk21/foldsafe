"""Class names become integers and categories become dummies; nothing is learned."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("mushrooms.csv")
y = LabelEncoder().fit_transform(df["class"])
X = pd.get_dummies(df.drop(columns="class"))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
print(RandomForestClassifier().fit(X_train, y_train).score(X_test, y_test))

"""A birth date is an attribute of a person, not the time of the row."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

patients = pd.read_csv("patients.csv")
born = pd.to_datetime(patients["birth_date"])
patients["age"] = 2024 - born.dt.year
X = patients[["age", "bmi", "smoker"]]
X_train, X_test, y_train, y_test = train_test_split(X, patients["diabetic"], random_state=0)
print(RandomForestClassifier().fit(X_train, y_train).score(X_test, y_test))

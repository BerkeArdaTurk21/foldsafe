"""A preprocessing class scales the whole frame in a method."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def run(self, frame):
        return self.scaler.fit_transform(frame)  # foldsafe-expect: FS001


df = pd.read_csv("diabetes.csv")
X = Preprocessor().run(df.drop("Outcome", axis=1))
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(SVC().fit(X_train, y_train).score(X_test, y_test))

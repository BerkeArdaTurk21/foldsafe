"""The scaler is fitted on train and test stacked together."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("sonar.csv")
X, y = df.drop(columns="label").values, df["label"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
sc = StandardScaler()
sc.fit(np.vstack((X_train, X_test)))  # foldsafe-expect: FS004
net = MLPClassifier().fit(sc.transform(X_train), y_train)
print(net.score(sc.transform(X_test), y_test))

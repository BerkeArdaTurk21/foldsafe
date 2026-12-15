"""Scaled data feeds a PCA plot; the model is cross-validated on the raw columns."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("wine.csv")
X, y = df.drop(columns="type"), df["type"]
points = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
plt.scatter(points[:, 0], points[:, 1], c=y)
plt.savefig("pca.png")
print(cross_val_score(RandomForestClassifier(), X, y, cv=5).mean())

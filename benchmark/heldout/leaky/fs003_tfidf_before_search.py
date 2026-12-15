"""The vocabulary and IDF weights come from all texts before the search."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV

reviews = pd.read_csv("reviews.csv")
vec = TfidfVectorizer(stop_words="english", max_features=20000)
bow = vec.fit_transform(reviews["text"])
gs = GridSearchCV(SGDClassifier(), {"alpha": [1e-4, 1e-3]}, cv=3, n_jobs=-1)
gs.fit(bow, reviews["stars"])  # foldsafe-expect: FS003
print(gs.best_params_)

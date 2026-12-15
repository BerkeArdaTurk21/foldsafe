"""The classic tutorial print of a grid result."""

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

dataset = pd.read_csv("pima.csv").values
X = dataset[:, 0:8]
Y = dataset[:, 8]
grid = GridSearchCV(estimator=KNeighborsClassifier(), param_grid={"n_neighbors": range(1, 30)})
grid_result = grid.fit(X, Y)
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))  # foldsafe-expect: FS007

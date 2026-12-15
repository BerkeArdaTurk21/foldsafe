"""After tuning on a validation set, the model is refitted on train + validation."""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

df = pd.read_csv("concrete.csv")
X, y = df.drop(columns="strength"), df["strength"]
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=0)
scores = {a: Ridge(alpha=a).fit(X_train, y_train).score(X_val, y_val) for a in (0.1, 1, 10)}
best = max(scores, key=scores.get)
final = Ridge(alpha=best).fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
print(final.score(X_test, y_test))

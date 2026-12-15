"""Daily price moves are cross-validated with shuffled stratified folds."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

prices = pd.read_csv("AAPL.csv").sort_values("Date")
prices["ret"] = prices["Close"].pct_change()
prices["up"] = (prices["ret"].shift(-1) > 0).astype(int)
prices = prices.dropna()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # foldsafe-expect: FS008
print(cross_val_score(RandomForestClassifier(), prices[["ret", "Volume"]], prices["up"], cv=skf))

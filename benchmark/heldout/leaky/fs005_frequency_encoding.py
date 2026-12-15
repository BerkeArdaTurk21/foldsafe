"""City frequencies are counted on all rows."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

df = pd.read_csv("bookings.csv")
freq = df["city"].value_counts(normalize=True)  # foldsafe-expect: FS005
df["city_freq"] = df["city"].map(freq)
X = df[["city_freq", "nights"]]
print(cross_val_score(LogisticRegression(), X, df["cancelled"], scoring="roc_auc").mean())

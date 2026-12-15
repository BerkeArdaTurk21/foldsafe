"""A Kaggle kernel fills ages with a group mean over train and test."""

import pandas as pd

train = pd.read_csv("../input/train.csv")
test = pd.read_csv("../input/test.csv")
all_data = pd.concat([train, test], sort=False).reset_index(drop=True)
title_age = all_data.groupby("Title")["Age"].transform("mean")  # foldsafe-expect: FS004
all_data["Age"] = all_data["Age"].fillna(title_age)
train = all_data[: len(train)]
test = all_data[len(train) :]

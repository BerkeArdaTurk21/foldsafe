# Rules

foldsafe reports one finding per leak, on one line, from the most specific rule
(see the precedence table in [`examples/README.md`](../examples/README.md)).
Every finding has three parts:

- **where**: file and line,
- **why**: what was seen on that line and why it leaks,
- **fix**: how to correct it, usually by moving the step into a scikit-learn (or imblearn) `Pipeline`.

A `Pipeline` is the general cure: it fits every step on the training rows of each split or
fold and only *transforms* the rows it is evaluated on, so nothing learned can come from them.

Severity `error` means the leak is certain from the code alone; `warning` means it is likely
but depends on intent or data. Status says whether the analyzer checks the rule yet.

Every example below is a shortened version of a script in [`examples/`](../examples/).

### What the analyzer follows

foldsafe reads code top to bottom and keeps track of where each variable's rows came from.

- **Followed:** reassignment (`X = scaler.fit_transform(X)`), `if` / `for` / `while` /
  `with` / `try` blocks, and the bodies of functions, methods and nested functions.
- **Calls to your own functions:** a call to a function defined in the same file or
  notebook is followed into its body with the call's arguments, and its return value is
  the call's value. So `X = preprocess(df)` carries the mark of a scaler fitted inside
  `preprocess`, and `evaluate(model, data=X_leak)` reaches the `cross_validate` inside
  `evaluate`. A finding points at the line inside the function. Calls are followed three
  levels deep, and a function that calls itself is not followed again. A function that is
  never called is still checked once, with its parameters unknown.
- **Your own data loaders:** a function from your own package that is given a data file
  path (`load_raw(DATA_DIR / "train.csv")`, `read_table("sales.xlsx")`) is treated as
  loading that file. Its body in the other file is not read.
- **Not followed (v0.1):** values stored on objects (`self.X = ...`), method calls on your
  own classes, lambdas, the bodies of helpers in other files, and code built dynamically
  (`exec`, `getattr`). In these cases foldsafe stays silent rather than guess. When a
  function returns rows of different origins from different branches, its result is not
  guessed either.
- Both branches of an `if` are assumed to run, so a leak behind a flag is still reported.

Wrappers and helpers from numpy and pandas keep the rows and marks of their input, so
`pd.DataFrame(scaler.fit_transform(X), columns=X.columns)` and `np.log1p(X_scaled)` are
followed. A file counts as test rows when `test` appears as a word in its path or variable
(`test.csv`, `DATA_DIR / "test.csv"`, `TEST_PATH`), but not `latest_prices.csv`.

A fit on all rows is reported when its output is split afterwards, or when it transforms
rows a split held out (`scaler.fit(X); scaler.transform(X_test)`), even if the split came
first. Transforming a separate test file is fine: that file was never part of the fit.

Four judgment calls keep false alarms down:

- **Unlisted classes count as transformers.** A custom or third-party class fitted on data
  (`MyEncoder().fit_transform(X, y)`) is treated like a scikit-learn one, and passing `y`
  counts as learning from the labels. A model fitted the same way leaves no trace, because
  only `transform` output carries the mark. Steps that learn nothing about the row values
  (`PolynomialFeatures`, `LabelEncoder`, `Normalizer`) never count.
- **Names decide what a held-out part is for.** In `X_train, X_cal = train_test_split(X)`, a
  held-out part whose name contains `val`, `valid`, `validation`, `cal`, `calib`,
  `calibration` or `dev` as a word is a validation set: fitting a calibrator on it, or
  refitting on train + validation, is not reported. Any other name counts as test rows.
- **A statistic is not rows.** `X_test.fillna(X_train.median())` and
  `y_test - y_train.mean()` keep the test rows; nothing is mixed.
- **Selecting rows ends "mixed".** `combined.iloc[:n]` may be just the train rows, so fitting
  on it is not reported. Leaks in `combined` itself are reported where they happen.

## FS001 · Preprocessor fitted on the full dataset before the train/test split

Severity: error · Status: active · Reported on: the `fit` / `fit_transform` call

**Why it leaks.** A scaler, imputer, encoder or PCA learns statistics (mean, scale, categories,
components) from every row it is fitted on. Fitted before the split, it has seen the test rows,
so they are no longer unseen data.

```python
X_scaled = StandardScaler().fit_transform(X)  # FS001
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

**Fix.** Split first, then fit on the training rows only; a `Pipeline` does this for you.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y)
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

Also reported for a manual `for train_idx, test_idx in cv.split(X_scaled)` loop.
Fitting on all rows *after* evaluation (to train the final model) is fine and not reported.

## FS002 · Target-aware feature selection fitted outside the split or CV loop

Severity: error · Status: active · Reported on: the selector's `fit` / `fit_transform` call

**Why it leaks.** `SelectKBest`, `RFE`, `SelectFromModel` and target encoders learn from `y`.
Fitted on all rows, they pick features using the labels of the very rows the model is later
scored on. This is the strongest form of preprocessing leakage, so it takes precedence over
FS001 and FS003 for the same fit.

```python
X_selected = SelectKBest(k=10).fit_transform(X, y)  # FS002
print(cross_val_score(LogisticRegression(), X_selected, y, cv=5).mean())
```

**Fix.** Put the selector inside the `Pipeline` and cross-validate (or split) the `Pipeline`,
so each fold selects on its own training rows.

```python
model = make_pipeline(SelectKBest(k=10), LogisticRegression())
print(cross_val_score(model, X, y, cv=5).mean())
```

## FS003 · Data preprocessed on all rows is passed into cross-validation or a search

Severity: error · Status: active · Reported on: the CV or search call (the message names the fit line)

**Why it leaks.** Cross-validation holds out each fold in turn, but the features were already
computed with every fold included. The CV score, and the hyperparameters a search picks with
it, are measured on rows that shaped the features.

```python
X_scaled = StandardScaler().fit_transform(X)
print(cross_val_score(SVC(), X_scaled, y, cv=5).mean())  # FS003
```

**Fix.** Give cross-validation (or `GridSearchCV`) the preprocessing and the model as one
`Pipeline`.

```python
model = make_pipeline(StandardScaler(), SVC())
print(cross_val_score(model, X, y, cv=5).mean())

search = GridSearchCV(model, {"svc__C": [0.1, 1, 10]}, cv=5).fit(X, y)
```

If the same preprocessed data is also split with `train_test_split`, the leak is reported once,
as FS001.

## FS004 · Test data used for fitting, or statistics computed on train + test combined

Severity: error · Status: active · Reported on: the `fit` on test rows, or the line that keeps the statistic

**Why it leaks.** Whatever is learned from the test rows (a refitted scaler, a median of train
and test together) is no longer a fair measure of how the model handles new data.

```python
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)  # FS004: refitted on test rows

full = pd.concat([train, test])
train["Age"] = train["Age"].fillna(full["Age"].median())  # FS004: median of train + test
```

**Fix.** Fit on the training rows and only `transform` / `predict` the test rows. A `Pipeline`
does exactly that.

```python
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

For a pandas statistic, compute it on the training rows and reuse it:

```python
median = train["Age"].median()
train["Age"] = train["Age"].fillna(median)
test["Age"] = test["Age"].fillna(median)
```

Printing a statistic of the combined data (exploration) is not reported; only a statistic that
is kept is. FS004 takes precedence over FS005.

## FS005 · pandas statistic on the full frame stored as a feature before the split

Severity: error · Status: active · Reported on: the line that computes the statistic

**Why it leaks.** `df["Age"].fillna(df["Age"].median())`, a hand-written z-score, or a group
target rate (`groupby(...)["Survived"].transform("mean")`) uses every row, including the
evaluation rows. A target rate even puts each row's own label into its features.

```python
df["Age"] = df["Age"].fillna(df["Age"].median())  # FS005
df["ticket_survival"] = df.groupby("Ticket")["Survived"].transform("mean")  # FS005
```

It is reported when the statistic is kept in data that is later split or cross-validated.
Printing a statistic (exploration) and row-wise operations such as `df[cols].sum(axis=1)`,
which use only each row's own values, are not reported. Neither is a statistic of all rows
used to fit a final model when nothing is evaluated afterwards.

**Fix.** Use a transformer inside the `Pipeline`, so the statistic is learned per fold.

```python
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
encoded = make_pipeline(TargetEncoder(), LogisticRegression())  # instead of a group target mean
print(cross_val_score(model, X, y, cv=5).mean())
```

## FS006 · Oversampling applied before the split or outside an imblearn Pipeline

Severity: error · Status: active · Reported on: the `fit_resample` call

**Why it leaks.** `SMOTE` interpolates new minority rows and `RandomOverSampler` copies them.
Done before the split, near-duplicates of the test rows land in training. Note that
scikit-learn's own `Pipeline` cannot hold a sampler; imblearn's can.

```python
X_res, y_res = SMOTE().fit_resample(X, y)  # FS006
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
```

Every sampler that creates rows counts: the `imblearn.over_sampling` classes, `SMOTEENN`,
`SMOTETomek`, `ClusterCentroids` (its centroids are computed from all rows) and any
unlisted class with a `fit_resample` method. Samplers that only remove rows
(`RandomUnderSampler`, `NearMiss`, `TomekLinks`, `EditedNearestNeighbours`) are not
reported: they copy nothing of a held-out row into training. Undersampling before the split
still leaves a test set with an artificial class balance, so its score does not describe
real data.

**Fix.** Use `imblearn.pipeline.make_pipeline`, which resamples the training folds only.

```python
from imblearn.pipeline import make_pipeline

model = make_pipeline(SMOTE(random_state=0), RandomForestClassifier(random_state=0))
print(cross_val_score(model, X, y, cv=5, scoring="f1").mean())
```

## FS007 · best_score_ from a hyperparameter search reported as the final score

Severity: warning · Status: active · Reported on: the line that reports or stores `best_score_`

**Why it leaks.** `best_score_` is the best of many settings evaluated on the same folds. It
chose the model, so it is biased upwards and cannot also grade it.

```python
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5).fit(X, y)
print(f"Accuracy: {search.best_score_:.3f}")  # FS007
```

Reported only when the search was fitted on all rows and the same file never grades the
tuned model fairly. `best_score_` printed next to `search.score(X_test, y_test)` is fine,
and so are nested CV, a labeled test file, a search fitted on the training rows, and
comparing `best_score_` to choose between searches. Predicting a test file without labels
(a Kaggle submission) does not count as an evaluation.

**Fix.** Score the tuned `Pipeline` on a held-out test set, or use nested cross-validation.

```python
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5)
search.fit(X_train, y_train)
print(search.score(X_test, y_test))

print(cross_val_score(search, X, y, cv=5).mean())  # nested CV
```

## FS008 · Shuffled split or KFold on data that has a date column

Severity: warning · Status: active · Reported on: the shuffled split or `KFold(shuffle=True)` call

**Why it leaks.** When rows are ordered in time, a shuffled split trains on the future to
predict the past, which the model can never do in production. It is a warning because the
dates may not matter for the task.

```python
df = pd.read_csv("sales.csv", parse_dates=["date"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)  # FS008
```

foldsafe needs evidence that the rows have dates: `parse_dates`, `pd.to_datetime`,
`astype("datetime64[ns]")`, `pd.date_range`, or `sort_values` / `set_index` on a column
named like a date (`date`, `order_date`, `timestamp`). The message names that line. A
column that is only called `date` is not enough. If the order of the rows does not matter
for your task, the warning does not apply.

**Fix.** Split by time: `TimeSeriesSplit` for cross-validation, or sort by date and split
without shuffling.

```python
model = make_pipeline(StandardScaler(), Ridge())
print(cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=5)).mean())

df = df.sort_values("date")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
```

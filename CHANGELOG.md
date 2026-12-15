# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Benchmark: precision and recall per rule on the development examples and on 40 held-out
  scripts whose labels were committed before the first run (82% precision, 72% recall).
- FS008 is active (warning): rows with dates are shuffled by `train_test_split`,
  `KFold(shuffle=True)`, `ShuffleSplit` or a search that uses one of them. The dates must
  show in the code (`parse_dates`, `pd.to_datetime`, sorting by a date column, ...). All
  eight rules of v0.1 are now active.
- FS007 is active (warning): `best_score_` of a search fitted on all rows is printed or
  stored, and the file never scores the tuned model on held-out rows or with nested CV.
  Tuning on training rows, a labeled test file, nested CV, `best_estimator_` scored on
  held-out rows, and comparisons between searches are not reported.
- FS006 is active: a sampler that creates rows (SMOTE, RandomOverSampler, ADASYN, SMOTEENN,
  SMOTETomek, ClusterCentroids, or an unlisted `fit_resample`) applied to all rows that are
  later split or cross-validated. Samplers that only remove rows are not reported.
- FS005 is active: a statistic of all rows (`median`, `mean`, `std`, `mode`, `value_counts`,
  `groupby(...).transform("mean")`, `np.mean(X, axis=0)`) that is kept in data later split or
  cross-validated. Reported where the statistic is computed, naming it. Printed statistics
  and row-wise operations (`sum(axis=1)`) are not reported.
- Calls to functions defined in the same file or notebook are followed into their body
  with the call's arguments, and the return value carries the marks of what happened
  inside. A scaler fitted in a `preprocess(df)` helper, a split done by a helper, and leaky
  features passed to an `evaluate(model, data=...)` helper that cross-validates are now
  found. Calls are followed three levels deep; recursion is not followed.
- A function from the project's own package that is given a data file path
  (`load_raw(DATA_DIR / "train.csv")`) counts as a data source, a test file when the path
  says `test`. Functions from `pathlib`, `os`, `joblib` and similar modules do not.

### Fixed
- False alarm: `X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)` and
  other tuple assignments were read as train and test mixed together.
- Missed leak: methods with `inplace=True` (`df.fillna(df.mean(), inplace=True)`) did not
  change the frame.
- Row-wise operations (`df[cols].sum(axis=1)`, `mean(axis="columns")`, `np.max(X, 1)`) were
  treated as column statistics; they now keep their rows and are never a statistic.
- A project located inside a folder named `venv` or similar was skipped entirely; only folders
  inside the given path count now.
- Missed leak: a fit on all rows that transforms held-out rows was not reported unless its
  output was split, so `split; scaler.fit(X); scaler.transform(X_test)` passed. It is now
  FS001 (FS002 if it learned from `y`). A separate test file stays fine: it has its own
  origin, `test_file`.
- Missed leak: estimators outside the transformer list used as transformers (LDA, KMeans)
  left no mark. Steps that learn nothing about the values (`PolynomialFeatures`,
  `LabelEncoder`) are now listed as stateless so they never count.
- Missed leak: conditional expressions, dicts passed to `pd.DataFrame`, `match` blocks, and
  more pandas readers (`read_sql`, `read_hdf`, ...) were not followed.
- False alarm: a statistic counted as rows, so `y_test - y_train.mean()` and
  `X_test.fillna(X_train.median())` were treated as train and test mixed.
- Missed leak: `pd.DataFrame(...)` and `np.asarray(...)` dropped the origin and marks of their
  input, and other numpy and pandas functions (`np.log1p`, `pd.get_dummies`) dropped the data
  entirely. `pd.DataFrame(scaler.fit_transform(X), columns=X.columns)` before a split is now
  reported, and `np.mean(both["Fare"])` counts as a statistic.
- Missed leak: function forms of the scalers (`scale`, `minmax_scale`, `robust_scale`, ...).
- False alarm: any path containing the letters "test" (`latest_prices.csv`) counted as test
  rows. It now has to be a word. `DATA_DIR / "test.csv"` and `TEST_PATH` are recognized too.
- False alarm: fitting on a held-out part named like a validation set (`X_val`, `X_cal`,
  `X_dev`), or refitting on train + validation, was reported as FS004. Found in
  scikit-learn's own calibration tests.
- False alarm: rows selected from combined train + test data (`both.iloc[:n]`) counted as
  mixed, so fitting on the train slice was reported as FS004.
- Missed leak: custom and third-party classes outside the catalog were ignored. Anything
  fitted on tracked data now counts as a transformer, so `MyEncoder().fit_transform(X, y)`
  before a split or CV call is reported.
- CI lint failed on README while local lint passed: the unpinned `ruff` dev dependency let CI
  install a newer release that also formats Python code blocks in Markdown. `ruff` is now
  pinned (`ruff==0.17.3`) so local and CI results match.

### Added
- Agent skill `skills/foldsafe/SKILL.md` with a fix catalog for every rule, and Claude Code
  plugin manifests (`.claude-plugin/`) so the repository installs with `/plugin install`.
- `foldsafe check` now reports findings, as text or as JSON (`--format json`), and exits 0 when
  no leak is found, 1 when one is, and 2 when a file could not be analyzed.
- Jupyter notebook support: code cells are joined in file order, findings point at a cell and
  a line (`eda.ipynb:cell 4:2`), IPython lines are ignored, and a cell that is not valid
  Python is skipped and named in the output. No new dependencies.
- Coverage measurement with `pytest-cov`; CI fails below 95% (currently 99%).
- Function, method and nested function bodies are analyzed: a leak inside `main()` is now
  found. Each body sees the module's imports and earlier variables, its parameters are
  unknown, and its assignments stay local. `return` expressions are evaluated too.
  `docs/rules.md` explains what the analyzer follows and what it does not.
- Seven new corpus examples for hard cases: reassignment inside `main()`, selection inside
  a loop, scaling behind a config flag, a test-row fit inside a helper, plus three near
  misses (names reused after the split, a Pipeline built by a factory, a manual fold loop).
- Every finding now has a reason and a fix: `Finding.message` says what was seen on that line
  and why it leaks, and the new `Finding.fix` gives the correction, usually a `Pipeline`
  pattern. Rules carry `why` and `fix` texts (`RuleInfo`); FS004 statistics get a pandas fix.
- `docs/rules.md`: every rule with its severity, status, the line it is reported on, why it
  leaks, a leaky example and the fixed code. A test keeps it in sync with the rule catalog.
- **FS004** is active: fitting any estimator on test rows (or on train and test rows mixed),
  and keeping a statistic (`median`, `mean`, `groupby(...).transform("mean")`, ...) computed
  on train + test rows combined. Statistic events also record whether the result is kept,
  so exploratory `print(...)` calls are not reported.
- **FS003** is active: data preprocessed on all rows that enters `cross_val_score`-style
  functions or `*SearchCV.fit` is reported on the CV call, naming the fit line. When the same
  data is also split, the leak is reported once, as FS001.
- **FS002** is active: a feature selector or target encoder that learned from the labels of
  all rows, whose output is split or cross-validated, is reported on the fit line. It takes
  precedence over FS001 and FS003 for the same fit.
- **FS001** is active: a preprocessor fitted on all rows whose output is split afterwards
  (by `train_test_split` or a manual `cv.split()` loop) is reported on the fit line.
  Checkers now receive the flow pass's events (`foldsafe.rules.checks`); the rule catalog
  moved to `foldsafe.rules.info`.
- Estimator recognition (`foldsafe.catalog`): preprocessors, target-aware selectors and
  encoders, imblearn samplers, pipelines (kind taken from their last step) and models.
  `fit`, `fit_transform` and `fit_resample` are recorded as fit events; a transformer fitted
  on all rows leaves a taint on everything it outputs, so it can be traced to a later split.
- Split and cross-validation events (`foldsafe.events`): `train_test_split` outputs become
  train/test values, CV splitters remember whether they shuffle, `for train_idx, test_idx in
  cv.split(X)` loops mark fold rows, and `cross_val_score`-style calls and `*SearchCV.fit`
  are recorded with the data they receive.
- Data-flow foundation (`foldsafe.flow`, `foldsafe.values`): import/alias resolution, data
  sources (`read_csv`, `np.load`, `sklearn.datasets`), row origins (full / train / test /
  combined) and how they propagate through columns, methods, arithmetic and `concat`.
- Labeled example corpus: 18 leaky and 18 clean scripts covering FS001–FS008, with
  `# foldsafe-expect` markers and a precedence table (one finding per leak).
- Rule catalog (`foldsafe.rules.RULES`), `Finding` type, and `analyze_source()` entry point;
  no checkers are registered yet.
- Corpus tests: every example parses, markers match file names, each rule has at least two
  leaky and two clean examples, and analyzer output must equal the markers for active rules.
- Project skeleton: `pyproject.toml`, `foldsafe` CLI with `--version` and a `check` command
  that collects `.py` / `.ipynb` files (no rules active yet), tests, CI.

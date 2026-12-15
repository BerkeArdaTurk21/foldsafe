# Benchmark

How often foldsafe finds a labeled leak (recall), and how often a finding is a real one
(precision). A finding is correct only when both the rule and the line match the label.

```console
$ python benchmark/run.py            # both sets
$ python benchmark/run.py heldout    # one set
```

## The two sets

- **Development** ([`examples/`](../examples/)): the scripts the rules were built against.
  Every rule passes them by design, so 100% here says that nothing broke, not how good
  foldsafe is. Read it like a training score.
- **Held-out** ([`heldout/`](heldout/)): 24 leaky and 16 clean scripts, written after all
  eight rules were finished and including patterns that looked hard. The labels were
  committed (`4daa770`) before foldsafe was run on them.

## First run on the held-out set

Version `01bc1e4`, 2026-12-15. These numbers are the honest estimate and are not updated.

| Rule | Found | Missed | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| FS001 | 2 | 1 | 0 | 100% | 67% |
| FS002 | 1 | 2 | 0 | 100% | 33% |
| FS003 | 3 | 0 | 0 | 100% | 100% |
| FS004 | 3 | 0 | 3 | 50% | 100% |
| FS005 | 3 | 1 | 0 | 100% | 75% |
| FS006 | 2 | 1 | 0 | 100% | 67% |
| FS007 | 2 | 1 | 0 | 100% | 67% |
| FS008 | 2 | 1 | 1 | 67% | 67% |
| **All** | 18 | 7 | 4 | 82% | 72% |

## What the first run changed

Two findings were fixed right away:

- **False alarm:** `train, test = train.copy(), test.copy()` was read as train and test
  mixed together. Each name now gets its own value.
- **Miss:** `df.fillna(df.mean(), inplace=True)` was not seen as changing `df`. After the fix
  foldsafe found the same leak, seven times, in a real student notebook.

Still missed, in the order they are likely to matter:

- column names chosen on all rows: `X.columns[selector.get_support()]`, or a threshold on
  `df.corr()["target"]` (FS002)
- preprocessing in a method of your own class (FS001)
- `sklearn.utils.resample` before the split (FS006)
- `cv_results_["mean_test_score"].max()` reported as the score (FS007)
- `df.sample(frac=1)` on dated rows, then a cut by position (FS008)

And one known false alarm: a date that describes the row, such as a birth date, looks the
same as the time of the row (FS008, a warning).

## Current version

A test keeps this section equal to the output of `benchmark/run.py`.

<!-- results -->
### development: 39 leaky, 38 clean scripts

| Rule | Found | Missed | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| FS001 | 10 | 0 | 0 | 100% | 100% |
| FS002 | 7 | 0 | 0 | 100% | 100% |
| FS003 | 4 | 0 | 0 | 100% | 100% |
| FS004 | 6 | 0 | 0 | 100% | 100% |
| FS005 | 6 | 0 | 0 | 100% | 100% |
| FS006 | 3 | 0 | 0 | 100% | 100% |
| FS007 | 3 | 0 | 0 | 100% | 100% |
| FS008 | 3 | 0 | 0 | 100% | 100% |
| **All** | 42 | 0 | 0 | 100% | 100% |

### heldout: 24 leaky, 16 clean scripts

| Rule | Found | Missed | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| FS001 | 2 | 1 | 0 | 100% | 67% |
| FS002 | 1 | 2 | 0 | 100% | 33% |
| FS003 | 3 | 0 | 0 | 100% | 100% |
| FS004 | 3 | 0 | 0 | 100% | 100% |
| FS005 | 4 | 0 | 0 | 100% | 100% |
| FS006 | 2 | 1 | 0 | 100% | 67% |
| FS007 | 2 | 1 | 0 | 100% | 67% |
| FS008 | 2 | 1 | 1 | 67% | 67% |
| **All** | 19 | 6 | 1 | 95% | 76% |

- missed FS001: `leaky/fs001_scaler_in_a_class.py:14`
- missed FS002: `leaky/fs002_correlation_with_target.py:8`
- missed FS002: `leaky/fs002_get_support_columns.py:11`
- missed FS006: `leaky/fs006_sklearn_resample.py:11`
- missed FS007: `leaky/fs007_max_of_cv_results.py:11`
- missed FS008: `leaky/fs008_sample_then_slice.py:7`
- false alarm FS008: `clean/fs008_birth_dates.py:11`
<!-- /results -->

## What this does not show

- The held-out scripts are short and were written by the same author as the rules. They are
  not a random sample of real notebooks, and with 25 labels one finding moves recall by 4
  points.
- Once a miss is fixed, its script no longer measures anything new. Scores after a fix are
  development scores.

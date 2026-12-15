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

## What this does not show

- The held-out scripts are short and were written by the same author as the rules. They are
  not a random sample of real notebooks, and with 25 labels one finding moves recall by 4
  points.
- Once a miss is fixed, its script no longer measures anything new. Scores after a fix are
  development scores.

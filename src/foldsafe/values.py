"""Abstract values the data-flow pass tracks for variables (see flow.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Origin(str, Enum):
    """Which rows a data value was computed from."""

    FULL = "full"  # all labeled rows, before any split
    TRAIN = "train"  # training side of a split
    VALIDATION = "validation"  # held-out rows named X_val, X_cal, X_dev: not the final test set
    TEST = "test"  # held-out side of a split
    TEST_FILE = "test_file"  # a separate test file: rows no fit on the labeled data has seen
    COMBINED = "combined"  # train and test rows mixed together


@dataclass(frozen=True)
class Taint:
    """A mark a value carries: what happened to its rows, and on which line.

    "date" means the rows are known to have dates; it only matters to FS008. The other
    kinds are fits on full data whose output flowed into the value.
    """

    line: int
    kind: str  # "preprocess" | "select" | "resample" | "stat" | "date"


@dataclass(frozen=True)
class DataValue:
    """A dataset, column, array or anything derived from one."""

    origin: Origin
    taints: frozenset[Taint] = frozenset()
    summary: bool = False  # a statistic of the rows (df.mean()), not rows themselves


@dataclass(frozen=True)
class SplitterValue:
    """A cross-validation splitter object such as KFold(shuffle=True)."""

    cls: str  # qualified class name
    shuffled: bool  # rows are shuffled before they are assigned to folds
    line: int = field(default=0, compare=False)  # where it was constructed


@dataclass(frozen=True)
class SearchValue:
    """A hyperparameter search object such as GridSearchCV(...)."""

    cls: str
    shuffled: bool  # its cv splitter shuffles rows
    line: int = 0  # where it was constructed; identifies the search across variables
    splitter_line: int = 0  # where its cv splitter was constructed
    fit_origin: Origin | None = None  # rows it was last fitted on
    is_best: bool = False  # this is search.best_estimator_, a single fitted model


@dataclass(frozen=True)
class EstimatorValue:
    """An estimator object; `fit_*` fields are set once it has been fitted."""

    cls: str  # qualified class or factory name
    kind: str  # see catalog.py
    fit_origin: Origin | None = None  # rows it was last fitted on
    fit_taint: Taint | None = None  # left on transform output when fitted on full data


@dataclass(frozen=True)
class IndexValue:
    """Row positions of one side of a fold: `train_idx` or `test_idx`."""

    side: Origin  # TRAIN or TEST


# Transient values: they only exist while a statement is being evaluated.


@dataclass(frozen=True)
class DataTuple:
    """Several data values at once: train_test_split's parts or fit_resample's (X, y)."""

    parts: tuple[DataValue | None, ...]


@dataclass(frozen=True)
class FoldIndices:
    """What iterating over `cv.split(X)` yields: (train_idx, test_idx) pairs."""


@dataclass(frozen=True)
class Enumerated:
    """`enumerate(x)`: (counter, item) pairs."""

    item: FoldIndices


TrackedValue = DataValue | EstimatorValue | SplitterValue | SearchValue | IndexValue
Value = TrackedValue | DataTuple | FoldIndices | Enumerated


def merge_origins(first: Origin, second: Origin) -> Origin:
    """Origin of a value computed from two others."""
    if first == second:
        return first
    if {Origin.COMBINED, Origin.TEST, Origin.TEST_FILE} & {first, second}:
        return Origin.COMBINED
    if Origin.FULL not in (first, second):
        return Origin.TRAIN  # refitting on train + validation stays on the training side
    # FULL with TRAIN: the result still contains every labeled row.
    return Origin.FULL


def merge_data(values: list[DataValue]) -> DataValue | None:
    """Combine several data values into one; None when the list is empty."""
    if not values:
        return None
    # A statistic adds no rows: X_test.fillna(X_train.median()) is still the test rows.
    rows = [value for value in values if not value.summary]
    origin_sources = rows or values
    origin = origin_sources[0].origin
    for value in origin_sources:
        origin = merge_origins(origin, value.origin)
    taints: frozenset[Taint] = frozenset()
    for value in values:
        taints |= value.taints
    return DataValue(origin, taints, summary=not rows)

"""Events the data-flow pass records for the rule checkers."""

from __future__ import annotations

from dataclasses import dataclass

from foldsafe.values import DataValue, Origin


@dataclass(frozen=True)
class SplitEvent:
    """Rows are divided into train and test: train_test_split or cv.split()."""

    line: int
    kind: str  # "train_test_split" | "cv_split"
    inputs: tuple[DataValue, ...]  # the data that was split, as it was at that moment
    shuffled: bool
    splitter_line: int = 0  # the train_test_split call, or where the splitter was made


@dataclass(frozen=True)
class CVEvent:
    """Data enters cross-validation: cross_val_score(...) or search.fit(X, y)."""

    line: int
    consumer: str  # qualified function name, or "<SearchClass>.fit"
    data: DataValue | None  # the X argument; None when it is not tracked
    shuffled: bool  # the cv splitter shuffles rows
    splitter_line: int = 0  # where the cv splitter was made


@dataclass(frozen=True)
class FitEvent:
    """An estimator learns from data: fit(X), fit_transform(X, y) or fit_resample(X, y)."""

    line: int
    cls: str
    kind: str  # see catalog.py
    method: str  # "fit" | "fit_transform" | "fit_resample"
    data: DataValue | None  # the X argument; None when it is not tracked
    uses_y: bool


@dataclass(frozen=True)
class StatEvent:
    """A statistic is computed from data: df["Age"].median(), groupby(...).transform("mean")."""

    line: int
    method: str  # "median", "mean", ... or "transform:mean"
    data: DataValue  # the rows the statistic was computed from
    stored: bool  # inside an assignment, so the result is kept (not just printed)


@dataclass(frozen=True)
class HeldOutTransformEvent:
    """Held-out rows go through something fitted on all rows: scaler.transform(X_test)."""

    line: int
    data: DataValue  # the output, carrying the taint of the full-data fit


@dataclass(frozen=True)
class BestScoreEvent:
    """search.best_score_ is read outside a comparison: printed, saved or stored."""

    line: int
    search_line: int  # SearchValue.line of the search it belongs to
    fit_origin: Origin | None  # rows the search was fitted on


@dataclass(frozen=True)
class SearchEvaluatedEvent:
    """The tuned model is scored fairly: on held-out rows, or inside an outer CV loop."""

    line: int
    search_line: int


Event = (
    SplitEvent
    | CVEvent
    | FitEvent
    | StatEvent
    | HeldOutTransformEvent
    | BestScoreEvent
    | SearchEvaluatedEvent
)

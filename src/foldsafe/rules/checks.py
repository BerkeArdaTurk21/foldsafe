"""Rule checkers. Each reads the events of the flow pass and returns findings.

One leak produces one finding, from the most specific rule (examples/README.md):
the taint kind of a full-data fit decides between FS001/FS003 (preprocess) and
FS002 (select), so the rules never report the same fit twice.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from foldsafe.events import (
    BestScoreEvent,
    CVEvent,
    FitEvent,
    HeldOutTransformEvent,
    SearchEvaluatedEvent,
    SplitEvent,
    StatEvent,
)
from foldsafe.findings import Finding
from foldsafe.flow import FlowState
from foldsafe.rules.info import RULES
from foldsafe.values import Origin, Taint

Checker = Callable[[FlowState, str], Iterable[Finding]]


def finding(code: str, path: str, line: int, message: str, fix: str | None = None) -> Finding:
    """A finding with the rule's severity and fix, unless a more specific fix is given."""
    rule = RULES[code]
    return Finding(code, path, line, message, rule.severity, fix or rule.fix)


def short_name(qualified: str) -> str:
    """sklearn.preprocessing.StandardScaler -> StandardScaler."""
    return qualified.rsplit(".", 1)[-1]


def split_taints(state: FlowState) -> set[Taint]:
    """Taints of fits that saw rows held out by a split.

    Either the fit's output is split afterwards, or a fit on all rows transforms
    rows a split held out, as in scaler.fit(X); scaler.transform(X_test).
    """
    taints: set[Taint] = set()
    for event in state.events:
        if isinstance(event, SplitEvent):
            for value in event.inputs:
                taints |= value.taints
        elif isinstance(event, HeldOutTransformEvent):
            taints |= event.data.taints
    return taints


def cv_taints(state: FlowState) -> set[Taint]:
    """Taints carried by data that enters cross-validation or a hyperparameter search."""
    taints: set[Taint] = set()
    for event in state.events:
        if isinstance(event, CVEvent) and event.data is not None:
            taints |= event.data.taints
    return taints


def check_fs001(state: FlowState, path: str) -> Iterator[Finding]:
    """A preprocessor fitted on all rows, whose output is split afterwards."""
    leaked = {taint for taint in split_taints(state) if taint.kind == "preprocess"}
    for taint in sorted(leaked, key=lambda taint: taint.line):
        yield finding(
            "FS001",
            path,
            taint.line,
            "Preprocessor is fitted on all rows, including the rows held out for "
            "evaluation, so the test rows of the train/test split shaped what it learned.",
        )


def check_fs002(state: FlowState, path: str) -> Iterator[Finding]:
    """A selector that learned from y on all rows, whose output is split or cross-validated."""
    reached = split_taints(state) | cv_taints(state)
    leaked = {taint for taint in reached if taint.kind == "select"}
    for taint in sorted(leaked, key=lambda taint: taint.line):
        yield finding(
            "FS002",
            path,
            taint.line,
            "Feature selection (or target encoding) learns from the labels of all rows, "
            "including the rows its output is later evaluated on.",
        )


def check_fs003(state: FlowState, path: str) -> Iterator[Finding]:
    """Data preprocessed on all rows enters cross-validation or a search.

    Reported on the CV call, once per call. A fit whose output is also split is
    already reported as FS001 and is skipped here.
    """
    already_split = split_taints(state)
    for event in state.events:
        if not isinstance(event, CVEvent) or event.data is None:
            continue
        leaked = {
            taint
            for taint in event.data.taints
            if taint.kind == "preprocess" and taint not in already_split
        }
        if leaked:
            fit_lines = ", ".join(
                state.describe_line(line) for line in sorted(t.line for t in leaked)
            )
            yield finding(
                "FS003",
                path,
                event.line,
                f"Data preprocessed on all rows (fitted on {fit_lines}) is cross-validated, "
                "so every validation fold was seen by the preprocessing.",
            )


# FS004 for a statistic: a pandas fix fits better than the estimator-oriented default.
STAT_FIX = (
    "Compute the statistic on the training rows and reuse it for the test rows: median = "
    'train["Age"].median(); test["Age"] = test["Age"].fillna(median). Or use SimpleImputer '
    "in a Pipeline."
)


def check_fs004(state: FlowState, path: str) -> Iterator[Finding]:
    """Test rows used for fitting, or a statistic of train + test rows that is kept."""
    reported: set[int] = set()
    for event in state.events:
        if event.line in reported:
            continue
        if isinstance(event, FitEvent) and event.data is not None:
            if event.data.origin in (Origin.TEST, Origin.TEST_FILE):
                reported.add(event.line)
                yield finding(
                    "FS004",
                    path,
                    event.line,
                    f"{short_name(event.cls)} is fitted on test rows, so the evaluation data "
                    "shapes what it learns.",
                )
            elif event.data.origin is Origin.COMBINED:
                reported.add(event.line)
                yield finding(
                    "FS004",
                    path,
                    event.line,
                    f"{short_name(event.cls)} is fitted on train and test rows together, so the "
                    "evaluation data shapes what it learns.",
                )
        elif isinstance(event, StatEvent) and event.stored and event.data.origin is Origin.COMBINED:
            reported.add(event.line)
            yield finding(
                "FS004",
                path,
                event.line,
                f"A statistic ({event.method}) is computed on train and test rows combined "
                "and kept, so the test rows shape the values the model sees.",
                STAT_FIX,
            )


def check_fs005(state: FlowState, path: str) -> Iterator[Finding]:
    """A statistic of all rows, kept in data that is later split or cross-validated.

    Reported where the statistic is computed. A statistic of train + test combined is
    FS004 instead: its rows are COMBINED, not FULL, so it never carries a "stat" mark.
    """
    reached = split_taints(state) | cv_taints(state)
    leaked = {taint for taint in reached if taint.kind == "stat"}
    for taint in sorted(leaked, key=lambda taint: taint.line):
        methods = sorted(
            {
                event.method.rsplit(":", 1)[-1]
                for event in state.events
                if isinstance(event, StatEvent) and event.line == taint.line
            }
        )
        named = " and ".join(methods) or "statistic"
        yield finding(
            "FS005",
            path,
            taint.line,
            f"The {named} is computed on all rows, including the rows held out for "
            "evaluation, and kept in data that is later split or cross-validated.",
        )


def check_fs006(state: FlowState, path: str) -> Iterator[Finding]:
    """Rows oversampled from all data, then split or cross-validated."""
    reached = split_taints(state) | cv_taints(state)
    leaked = {taint for taint in reached if taint.kind == "resample"}
    for taint in sorted(leaked, key=lambda taint: taint.line):
        yield finding(
            "FS006",
            path,
            taint.line,
            "Oversampling is applied to all rows before they are split or cross-validated, "
            "so copies or interpolations of the held-out rows end up in training.",
        )


def check_fs007(state: FlowState, path: str) -> Iterator[Finding]:
    """best_score_ of a search on all rows is reported, and nothing grades the tuned model.

    Silent when the search was fitted on training rows (a held-out set exists) or on data
    that cannot be traced, and when the file scores the tuned model on held-out rows or
    cross-validates the search itself (nested CV).
    """
    evaluated = {
        event.search_line for event in state.events if isinstance(event, SearchEvaluatedEvent)
    }
    reported: set[int] = set()
    for event in state.events:
        if not isinstance(event, BestScoreEvent) or event.line in reported:
            continue
        if event.fit_origin is Origin.FULL and event.search_line not in evaluated:
            reported.add(event.line)
            yield finding(
                "FS007",
                path,
                event.line,
                "best_score_ is the best of many settings scored on the same folds, so it is "
                "biased upwards, and the tuned model is never scored on held-out rows or with "
                "nested CV.",
            )


def check_fs008(state: FlowState, path: str) -> Iterator[Finding]:
    """Rows with dates are shuffled by train_test_split or by a cross-validation splitter."""
    reported: set[int] = set()
    for event in state.events:
        if isinstance(event, SplitEvent):
            data = event.inputs
        elif isinstance(event, CVEvent):
            data = (event.data,) if event.data is not None else ()
        else:
            continue
        dates = {taint.line for value in data for taint in value.taints if taint.kind == "date"}
        if not event.shuffled or not dates or event.splitter_line in reported:
            continue
        reported.add(event.splitter_line)
        yield finding(
            "FS008",
            path,
            event.splitter_line,
            f"The rows have dates ({state.describe_line(min(dates))}), but this split shuffles "
            "them, so the model trains on rows from after the ones it is evaluated on.",
        )


# One checker per rule, keyed by rule code.
CHECKERS: dict[str, Checker] = {
    "FS001": check_fs001,
    "FS002": check_fs002,
    "FS003": check_fs003,
    "FS004": check_fs004,
    "FS005": check_fs005,
    "FS006": check_fs006,
    "FS007": check_fs007,
    "FS008": check_fs008,
}

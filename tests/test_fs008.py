"""FS008: rows with dates are shuffled by a split or a cross-validation splitter."""

from __future__ import annotations

import textwrap

import pytest

from foldsafe.analyzer import analyze_source

HEADER = """\
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV, KFold, ShuffleSplit, TimeSeriesSplit, cross_val_score, train_test_split
)
"""


def found(body: str) -> list[tuple[str, int]]:
    source = HEADER + textwrap.dedent(body)
    return [(f.rule, f.line) for f in analyze_source(source)]


@pytest.mark.parametrize(
    "load",
    [
        'df = pd.read_csv("a.csv", parse_dates=["date"])',
        'df = pd.read_csv("a.csv", index_col=0, parse_dates=True)',
        'df = pd.read_csv("a.csv", parse_dates=DATE_COLUMNS)',
        'df = pd.read_csv("a.csv"); df["day"] = pd.to_datetime(df["day"])',
        'df = pd.read_csv("a.csv"); df["day"] = df["day"].astype("datetime64[ns]")',
        'df = pd.read_csv("a.csv").sort_values("order_date")',
        'df = pd.read_csv("a.csv").sort_values(by=["store", "timestamp"])',
        'df = pd.read_csv("a.csv").set_index("datetime")',
        'df = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=9), "x": range(9)})',
    ],
)
def test_evidence_of_dates(load):
    assert found(f"{load}\nX = df[['x']]\ntrain, test = train_test_split(X)\n") == [("FS008", 7)]


DATED = 'df = pd.read_csv("a.csv", parse_dates=["date"])\nX, y = df[["x"]], df["y"]\n'


@pytest.mark.parametrize(
    ("body", "line"),
    [
        ("cv = KFold(5, shuffle=True)\nprint(cross_val_score(None, X, y, cv=cv))\n", 7),
        ("print(\n    cross_val_score(None, X, y, cv=KFold(5, shuffle=True))\n)\n", 8),
        ("cv = ShuffleSplit(5)\nsearch = GridSearchCV(None, {}, cv=cv)\nsearch.fit(X, y)\n", 7),
        ("cv = KFold(5, shuffle=True)\nfor train_idx, test_idx in cv.split(X):\n    pass\n", 7),
    ],
    ids=["cross-val", "inline-splitter", "search", "fold-loop"],
)
def test_shuffling_splitters_are_reported_where_they_are_created(body, line):
    assert found(DATED + body) == [("FS008", line)]


@pytest.mark.parametrize(
    "body",
    [
        DATED + "train, test = train_test_split(X, shuffle=False)\n",
        DATED + "print(cross_val_score(None, X, y, cv=TimeSeriesSplit(5)))\n",
        DATED + "print(cross_val_score(None, X, y, cv=KFold(5)))\n",
        DATED + "print(cross_val_score(None, X, y, cv=5))\n",
        'df = pd.read_csv("a.csv", parse_dates=False)\ntrain, test = train_test_split(df)\n',
        'df = pd.read_csv("a.csv", parse_dates=[])\ntrain, test = train_test_split(df)\n',
        # A column name alone is not evidence, and "update_count" is not a date.
        'df = pd.read_csv("a.csv").drop(columns=["date"])\ntrain, test = train_test_split(df)\n',
        'df = pd.read_csv("a.csv").sort_values("update_count")\na, b = train_test_split(df)\n',
        # Another frame has the dates.
        DATED + 'other = pd.read_csv("b.csv")\ntrain, test = train_test_split(other)\n',
    ],
    ids=[
        "no-shuffle",
        "time-series-split",
        "plain-kfold",
        "integer-cv",
        "parse-dates-false",
        "parse-dates-empty",
        "column-name-only",
        "not-a-date-name",
        "other-frame",
    ],
)
def test_clean_splits(body):
    assert found(body) == []


def test_message_names_the_line_with_the_dates():
    source = HEADER + DATED + "train, test = train_test_split(X)\n"
    (finding,) = analyze_source(source)
    assert "line 5" in finding.message
    assert finding.severity.value == "warning"

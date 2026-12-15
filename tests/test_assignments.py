"""Assignments that unpack several values at once, and methods that change data in place."""

from __future__ import annotations

import ast
import textwrap

import pytest

from foldsafe.analyzer import analyze_source
from foldsafe.flow import FlowState, run_flow
from foldsafe.values import DataValue, EstimatorValue, Origin

HEADER = """\
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("train.csv")
"""


def flow(body: str) -> FlowState:
    return run_flow(ast.parse(HEADER + textwrap.dedent(body)))


def found(body: str) -> list[tuple[str, int]]:
    return [(f.rule, f.line) for f in analyze_source(HEADER + textwrap.dedent(body))]


def test_each_name_gets_its_own_value():
    state = flow("train, test = train_test_split(df)\ntrain, test = train.copy(), test.copy()\n")
    assert state.env["train"] == DataValue(Origin.TRAIN)
    assert state.env["test"] == DataValue(Origin.TEST)


def test_values_are_read_before_any_name_changes():
    state = flow("a, b = train_test_split(df)\na, b = b, a\n")
    assert state.env["a"] == DataValue(Origin.TEST)
    assert state.env["b"] == DataValue(Origin.TRAIN)


def test_mixed_kinds_and_chained_targets():
    state = flow("scaler, n = p, q = StandardScaler(), 3\n")
    assert isinstance(state.env["scaler"], EstimatorValue)
    assert isinstance(state.env["p"], EstimatorValue)
    assert "n" not in state.env and "q" not in state.env


def test_starred_targets_still_share_the_rows():
    state = flow("first, *rest = df, df\n")
    assert state.env["first"] == DataValue(Origin.FULL)


def test_scaling_both_parts_on_one_line_is_clean():
    body = """\
    X_train, X_test = train_test_split(df)
    scaler = StandardScaler()
    X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)
    second = StandardScaler().fit(X_train)
    """
    assert found(body) == []


@pytest.mark.parametrize(
    "statement",
    [
        "df.fillna(df.mean(), inplace=True)",
        'df["Age"].fillna(df["Age"].median(), inplace=True)',
    ],
)
def test_in_place_fill_before_the_split_is_reported(statement):
    assert found(f"{statement}\ntrain, test = train_test_split(df)\n") == [("FS005", 5)]


def test_in_place_methods_return_nothing():
    state = flow("result = df.dropna(inplace=True)\n")
    assert "result" not in state.env
    assert state.env["df"] == DataValue(Origin.FULL)


def test_inplace_false_does_not_change_the_frame():
    assert found("df.fillna(df.mean(), inplace=False)\na, b = train_test_split(df)\n") == []

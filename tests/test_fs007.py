"""FS007: best_score_ of a search on all rows reported without an unbiased evaluation."""

from __future__ import annotations

import textwrap

import pytest

from foldsafe.analyzer import analyze_source

HEADER = """\
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
df = pd.read_csv("train.csv")
X, y = df.drop(columns="t"), df["t"]
grid = {"C": [0.1, 1, 10]}
"""


def found(body: str) -> list[tuple[str, int]]:
    source = HEADER + textwrap.dedent(body)
    return [(f.rule, f.line) for f in analyze_source(source)]


@pytest.mark.parametrize(
    ("body", "line"),
    [
        (
            """\
            search = GridSearchCV(LogisticRegression(), grid, cv=5)
            search.fit(X, y)
            print(search.best_score_)
            """,
            9,
        ),
        (
            """\
            search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
            accuracy = round(search.best_score_, 3)
            """,
            8,
        ),
        (
            """\
            def tune(features, target):
                return GridSearchCV(LogisticRegression(), grid).fit(features, target)
            print(tune(X, y).best_score_)
            """,
            9,
        ),
        (
            """\
            results = {}
            for name in ("a", "b"):
                search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
                results[name] = search.best_score_
            """,
            10,
        ),
    ],
    ids=["fit-statement", "chained-fit", "helper", "loop"],
)
def test_reported_best_score_is_found(body, line):
    assert found(body) == [("FS007", line)]


def test_predicting_an_unlabeled_test_file_is_not_an_evaluation():
    body = """\
    test = pd.read_csv("test.csv")
    search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
    submission = search.predict(test)
    print(search.best_score_)
    """
    assert found(body) == [("FS007", 10)]


@pytest.mark.parametrize(
    "body",
    [
        # Tuned on training rows: a held-out set exists.
        """\
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        search = GridSearchCV(LogisticRegression(), grid).fit(X_train, y_train)
        print(search.best_score_)
        """,
        # Nested CV scores the whole search.
        """\
        search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
        print(search.best_score_, cross_val_score(search, X, y, cv=5).mean())
        """,
        # Scored on a labeled test file.
        """\
        test = pd.read_csv("test.csv")
        search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
        print(search.best_score_, search.score(test.drop(columns="t"), test["t"]))
        """,
        # The best estimator is scored on held-out rows.
        """\
        test = pd.read_csv("test.csv")
        search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
        best = search.best_estimator_
        print(search.best_score_, best.score(test.drop(columns="t"), test["t"]))
        """,
        # A helper does the held-out scoring.
        """\
        def evaluate(model, features, target):
            return model.score(features, target)
        test = pd.read_csv("test.csv")
        search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
        print(search.best_score_, evaluate(search, test.drop(columns="t"), test["t"]))
        """,
        # Only compared, to choose between searches.
        """\
        search = GridSearchCV(LogisticRegression(), grid).fit(X, y)
        chosen = "logreg" if search.best_score_ > 0.8 else "baseline"
        """,
        # Fitted on data foldsafe cannot trace: silent rather than a guess.
        """\
        search = GridSearchCV(LogisticRegression(), grid).fit(mystery(), y)
        print(search.best_score_)
        """,
        # Not a search.
        """\
        print(load_model("search.pkl").best_score_)
        """,
    ],
    ids=[
        "tuned-on-train",
        "nested-cv",
        "labeled-test-file",
        "best-estimator",
        "helper-evaluation",
        "comparison",
        "unknown-data",
        "unknown-search",
    ],
)
def test_clean_uses_of_best_score(body):
    assert found(body) == []

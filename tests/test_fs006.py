"""FS006: oversampling all rows before a split or cross-validation."""

from __future__ import annotations

import textwrap

import pytest

from foldsafe.analyzer import analyze_source

HEADER = """\
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
df = pd.read_csv("fraud.csv")
X, y = df.drop(columns="label"), df["label"]
"""


def found(body: str) -> list[tuple[str, int]]:
    source = HEADER + textwrap.dedent(body)
    return [(f.rule, f.line) for f in analyze_source(source)]


@pytest.mark.parametrize(
    "sampler",
    [
        "imblearn.over_sampling.SMOTE",
        "imblearn.over_sampling.RandomOverSampler",
        "imblearn.over_sampling.ADASYN",
        "imblearn.over_sampling.BorderlineSMOTE",
        "imblearn.combine.SMOTEENN",
        "imblearn.combine.SMOTETomek",
        "imblearn.under_sampling.ClusterCentroids",  # synthesizes centroid rows
    ],
)
def test_sampler_that_creates_rows_before_split_is_reported(sampler):
    module, name = sampler.rsplit(".", 1)
    body = f"""\
    from {module} import {name}
    X_res, y_res = {name}().fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
    """
    assert found(body) == [("FS006", 6)]


def test_oversampling_before_cross_validation_is_reported():
    body = """\
    from imblearn.over_sampling import RandomOverSampler
    sampler = RandomOverSampler(random_state=0)
    X_res, y_res = sampler.fit_resample(X, y)
    print(cross_val_score(None, X_res, y_res, cv=5))
    """
    assert found(body) == [("FS006", 7)]


def test_oversampling_inside_a_helper_is_reported():
    body = """\
    from imblearn.over_sampling import SMOTE
    def balance(features, target):
        return SMOTE().fit_resample(features, target)
    X_res, y_res = balance(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
    """
    assert found(body) == [("FS006", 7)]


def test_unlisted_sampler_is_treated_as_oversampling():
    body = """\
    from mypkg.sampling import MyOversampler
    X_res, y_res = MyOversampler().fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
    """
    assert found(body) == [("FS006", 6)]


@pytest.mark.parametrize(
    "body",
    [
        # Row-removing undersamplers copy nothing into training.
        "from imblearn.under_sampling import RandomUnderSampler, NearMiss, TomekLinks\n"
        "X_a, y_a = RandomUnderSampler().fit_resample(X, y)\n"
        "X_b, y_b = NearMiss().fit_resample(X_a, y_a)\n"
        "X_c, y_c = TomekLinks().fit_resample(X_b, y_b)\n"
        "parts = train_test_split(X_c, y_c)\n",
        # Oversampling the training rows only.
        "from imblearn.over_sampling import SMOTE\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        "X_res, y_res = SMOTE().fit_resample(X_train, y_train)\n",
        # Inside an imblearn Pipeline, cross-validated.
        "from imblearn.over_sampling import SMOTE\n"
        "from imblearn.pipeline import make_pipeline\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "print(cross_val_score(make_pipeline(SMOTE(), LogisticRegression()), X, y, cv=5))\n",
        # Oversampling all rows to fit a final model, with nothing evaluated afterwards.
        "from imblearn.over_sampling import SMOTE\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "X_res, y_res = SMOTE().fit_resample(X, y)\n"
        "final = LogisticRegression().fit(X_res, y_res)\n",
    ],
    ids=["undersampling", "train-only", "imblearn-pipeline", "final-fit"],
)
def test_clean_resampling_is_not_reported(body):
    assert found(body) == []

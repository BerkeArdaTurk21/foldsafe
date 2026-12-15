"""The benchmark's labels are valid and its README shows the numbers of this version."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from foldsafe.rules import RULES

BENCHMARK = Path(__file__).resolve().parent.parent / "benchmark"
HELDOUT = sorted((BENCHMARK / "heldout").glob("*/*.py"))

spec = importlib.util.spec_from_file_location("benchmark_run", BENCHMARK / "run.py")
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run  # dataclasses look their module up here
spec.loader.exec_module(run)


@pytest.mark.parametrize("script", HELDOUT, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_heldout_labels_match_the_folder(script: Path):
    source = script.read_text(encoding="utf-8")
    ast.parse(source)
    rules = {rule for _, rule in run.expected_labels(source)}
    assert rules <= set(RULES)
    assert bool(rules) == (script.parent.name == "leaky")


def test_development_set_is_fully_solved():
    result = run.evaluate(run.SETS["development"])
    assert not result.missed and not result.false_alarms


def test_readme_shows_the_current_results():
    readme = (BENCHMARK / "README.md").read_text(encoding="utf-8")
    shown = readme.split("<!-- results -->")[1].split("<!-- /results -->")[0].strip()
    assert shown == "\n\n".join(run.report(name) for name in run.SETS), (
        "run `python benchmark/run.py` and update benchmark/README.md"
    )


def test_ratio_without_findings():
    assert run.ratio(0, 0) == "n/a"

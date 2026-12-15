"""Precision and recall of foldsafe on labeled scripts. Prints Markdown tables.

    python benchmark/run.py            # both sets
    python benchmark/run.py heldout    # one set

A finding counts as correct when its rule and line match a `# foldsafe-expect:` marker.
The scripts are parsed, never executed.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from foldsafe.analyzer import analyze_source
from foldsafe.rules import RULES

ROOT = Path(__file__).resolve().parent.parent
SETS = {
    "development": ROOT / "examples",
    "heldout": ROOT / "benchmark" / "heldout",
}
MARKER = re.compile(r"#\s*foldsafe-expect:\s*(.+)$")

Label = tuple[str, int, str]  # script name, line, rule


@dataclass
class Result:
    leaky: int = 0
    clean: int = 0
    found: set[Label] = field(default_factory=set)
    missed: set[Label] = field(default_factory=set)
    false_alarms: set[Label] = field(default_factory=set)


def expected_labels(source: str) -> set[tuple[int, str]]:
    labels = set()
    for number, line in enumerate(source.splitlines(), start=1):
        if match := MARKER.search(line):
            labels.update((number, code.strip()) for code in match.group(1).split(","))
    return labels


def evaluate(folder: Path) -> Result:
    result = Result()
    for kind in ("leaky", "clean"):
        scripts = sorted((folder / kind).glob("*.py"))
        setattr(result, kind, len(scripts))
        for script in scripts:
            source = script.read_text(encoding="utf-8")
            name = f"{kind}/{script.name}"
            expected = {(name, line, rule) for line, rule in expected_labels(source)}
            reported = {(name, f.line, f.rule) for f in analyze_source(source, name)}
            result.found |= expected & reported
            result.missed |= expected - reported
            result.false_alarms |= reported - expected
    return result


def ratio(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "n/a"


def table(result: Result) -> str:
    def row(title: str, found: int, missed: int, alarms: int) -> str:
        precision, recall = ratio(found, found + alarms), ratio(found, found + missed)
        return f"| {title} | {found} | {missed} | {alarms} | {precision} | {recall} |"

    counts = [
        Counter(rule for _, _, rule in labels)
        for labels in (result.found, result.missed, result.false_alarms)
    ]
    lines = [
        "| Rule | Found | Missed | False alarms | Precision | Recall |",
        "|---|---|---|---|---|---|",
        *(row(rule, *(count[rule] for count in counts)) for rule in RULES),
        row("**All**", *(count.total() for count in counts)),
    ]
    return "\n".join(lines)


def details(result: Result) -> str:
    lines = [f"- missed {rule}: `{name}:{line}`" for name, line, rule in sorted(result.missed)]
    lines += [
        f"- false alarm {rule}: `{name}:{line}`" for name, line, rule in sorted(result.false_alarms)
    ]
    return "\n".join(lines)


def report(name: str) -> str:
    result = evaluate(SETS[name])
    heading = f"### {name}: {result.leaky} leaky, {result.clean} clean scripts"
    return "\n\n".join(part for part in (heading, table(result), details(result)) if part)


def main(names: list[str]) -> None:
    print("\n\n".join(report(name) for name in names or SETS))


if __name__ == "__main__":
    main(sys.argv[1:])

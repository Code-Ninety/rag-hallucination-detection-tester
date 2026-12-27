"""The official data: the counts its authors publish, and a second count of our own."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from played.quotes import quotes
from rag_hallucination_detection_tester import Case, evaluate, load_cases
from rag_hallucination_detection_tester.core.baselines import BASELINES

KEY: dict[str, Any] = json.loads(
    (Path(__file__).parent / "key" / "expected.json").read_text("utf-8")
)
# Answers, answers with labels and labels, from the README of RAGTruth; two rows are summaries.
PUBLISHED = {
    "summary": (3768 + 1890, 1165 + 521, 1474 + 598),
    "qa": (5934, 1724, 2927),
    "data2txt": (6198, 4254, 9290),
}


def test_the_counts_that_the_authors_publish() -> None:
    cases = [case for split in ("test", "train") for case in load_cases(split, any_quality=True)]
    for task, expected in PUBLISHED.items():
        chosen = [case for case in cases if case.task == task]
        assert (
            len(chosen),
            sum(case.made_up for case in chosen),
            sum(len(case.marks) for case in chosen),
        ) == expected
    assert len(cases) == 17_790


@pytest.mark.parametrize("name", ["test", "test/any", "train", "train/any"])
def test_every_case_is_read_exactly(name: str) -> None:
    split, _, quality = name.partition("/")
    cases = load_cases(split, any_quality=bool(quality))
    digest = sha256()
    for case in cases:
        marks = [[m.start, m.end, m.kind, m.note, m.implicit_true] for m in case.marks]
        row = [case.id, case.task, case.context, case.question, case.answer, marks]
        digest.update(json.dumps(row).encode() + b"\n")
    assert len(cases) == KEY["cases"][name]["answers"]
    assert digest.hexdigest() == KEY["cases"][name]["sha256"]


def played(seed: int) -> Any:  # noqa: ANN401 - a checker may answer anything
    return lambda _context, _question, answer: quotes(answer, seed)


@pytest.mark.parametrize("checker", ["everything", "numbers", "words", "quotes-1", "quotes-2"])
@pytest.mark.parametrize("name", ["test", "test/any", "train"])
def test_the_figures_of_a_second_count(name: str, checker: str) -> None:
    split, _, quality = name.partition("/")
    check = BASELINES[checker] if checker in BASELINES else played(int(checker[-1]))
    report = evaluate(check, load_cases(split, any_quality=bool(quality)))
    expected = KEY["checkers"][f"{name}/{checker}"]
    for row in report.rows:
        a, c = row.rates, row.characters
        assert c is not None
        counted = [row.answers, a.made_up, a.flagged, a.found, c.made_up, c.flagged, c.found]
        assert counted == expected["rows"][row.name], row.name
    assert [row.name for row in report.rows] == ["summary", "data2txt", "qa", "all"]
    assert {kind.name: [kind.answers, kind.found] for kind in report.kinds} == expected["kinds"]


def test_the_marks_themselves_are_a_perfect_answer(ragtruth: list[Case]) -> None:
    marks = {
        (case.context, case.question, case.answer): [
            {"start": mark.start, "end": mark.end} for mark in case.marks
        ]
        for case in ragtruth
    }
    # Seven answers of the split are there twice, and people marked some of those differently.
    twice = len(ragtruth) - len(marks)
    report = evaluate(lambda *case: marks[case], ragtruth)
    assert len(report.missed) + len(report.false_alarms) <= twice <= 7

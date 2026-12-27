"""Asks a checker about every case and scores what it says."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import TypeAlias

from rag_hallucination_detection_tester.checkers.function import ask_function
from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case, turn
from rag_hallucination_detection_tester.core.scores import Report, check_threshold, score
from rag_hallucination_detection_tester.data import load_cases

Ask: TypeAlias = Callable[[Sequence[Case]], list[Answer]]


def evaluate(
    check: Callable[[str, str, str], object],
    cases: Sequence[Case] | None = None,
    *,
    threshold: float = 0.5,
) -> Report:
    """Test a Python function that takes context, question and answer."""
    # Before RAGTruth is fetched for nothing.
    check_threshold(threshold)
    chosen = load_cases() if cases is None else cases
    return measure(partial(ask_function, check), chosen, threshold)


def measure(ask: Ask, cases: Sequence[Case], threshold: float) -> Report:
    """Ask in the order of the SHA-256 of the ids, then score."""
    check_threshold(threshold)
    if not cases:
        raise ValueError("There are no cases")
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Two cases have the id {case.id}")
        seen.add(case.id)
    order = sorted(range(len(cases)), key=lambda place: turn(cases[place].id))
    asked = ask([cases[place] for place in order])
    answers = dict(zip(order, asked, strict=True))
    return score(cases, [answers[place] for place in range(len(cases))], threshold)

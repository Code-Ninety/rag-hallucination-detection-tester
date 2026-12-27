"""Asks a checker about every case and scores what it says."""

from collections.abc import Callable, Sequence
from typing import TypeAlias

from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case
from rag_hallucination_detection_tester.core.scores import Report

Ask: TypeAlias = Callable[[Sequence[Case]], list[Answer]]


def evaluate(
    check: Callable[[str, str, str], object],
    cases: Sequence[Case] | None = None,
    *,
    threshold: float = 0.5,
) -> Report:
    """Test a Python function that takes context, question and answer."""
    raise NotImplementedError


def measure(ask: Ask, cases: Sequence[Case], threshold: float) -> Report:
    """Ask in the order of the SHA-256 of the ids, then score."""
    raise NotImplementedError

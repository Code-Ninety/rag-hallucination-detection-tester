"""Writes a report as text or JSON."""

from collections.abc import Sequence

from rag_hallucination_detection_tester.core.cases import Case
from rag_hallucination_detection_tester.core.scores import Report


def as_text(
    report: Report, cases: Sequence[Case], examples: int = 3, missed: Sequence[str] = ()
) -> str:
    """Write the report for people; ``missed`` are the limits it stays below."""
    raise NotImplementedError


def as_json(report: Report) -> str:
    """Write the report as JSON, with ids and without any text of a case."""
    raise NotImplementedError

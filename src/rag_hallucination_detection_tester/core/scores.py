"""Counts right and wrong answers."""

from collections.abc import Sequence
from dataclasses import dataclass

from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case
from rag_hallucination_detection_tester.core.spans import Span


@dataclass(frozen=True, slots=True)
class Rates:
    """Counts of answers or of characters. A rate is ``None`` when its divisor is 0."""

    made_up: int
    flagged: int
    found: int

    @property
    def precision(self) -> float | None:
        """Give the share of the flagged ones that are made up."""
        raise NotImplementedError

    @property
    def recall(self) -> float | None:
        """Give the share of the made-up ones that are flagged."""
        raise NotImplementedError

    @property
    def f1(self) -> float | None:
        """Give the harmonic mean of the two."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class Row:
    """One task, or ``all``. ``answers`` counts those without an answer too, the rates do not."""

    name: str
    answers: int
    unanswered: int
    rates: Rates
    characters: Rates | None


@dataclass(frozen=True, slots=True)
class Kind:
    """Answers with at least one label of this kind, and how many of them were flagged."""

    name: str
    answers: int
    found: int


@dataclass(frozen=True, slots=True)
class Wrong:
    """A missed answer or a false alarm, with what the checker said."""

    id: str
    score: float
    spans: tuple[Span, ...]


@dataclass(frozen=True, slots=True)
class Best:
    """The threshold with the highest F1."""

    threshold: float
    rates: Rates


@dataclass(frozen=True, slots=True)
class Report:
    """The result. ``missed``, ``false_alarms`` and ``unanswered`` are sorted by ``turn``."""

    threshold: float
    rows: tuple[Row, ...]
    kinds: tuple[Kind, ...]
    missed: tuple[Wrong, ...]
    false_alarms: tuple[Wrong, ...]
    unanswered: tuple[tuple[str, str], ...]
    quotes_not_found: int
    best: Best | None


def check_threshold(threshold: float) -> None:
    """Raise ``ValueError`` for a threshold that is not from 0 to 1."""
    raise NotImplementedError


def score(cases: Sequence[Case], answers: Sequence[Answer], threshold: float) -> Report:
    """Compare the answers of the checker with the marks."""
    raise NotImplementedError


def limits_missed(
    report: Report, *, precision: float | None = None, recall: float | None = None
) -> tuple[str, ...]:
    """Say which limits (in percent) the last row stays below."""
    raise NotImplementedError

"""What a checker may answer."""

from dataclasses import dataclass
from typing import TypeAlias

from rag_hallucination_detection_tester.core.spans import Span

MAX_SPANS = 1000


@dataclass(frozen=True, slots=True)
class Verdict:
    """A usable answer.

    ``score`` is 1.0 or 0.0 for true, false and lists. ``spans`` are merged, ``None`` for true and
    for a number, empty for false. ``lost`` counts quotes that are not in the text.
    """

    score: float
    spans: tuple[Span, ...] | None = None
    lost: int = 0


@dataclass(frozen=True, slots=True)
class Failure:
    """No usable answer. ``reason`` is in our words and never holds text of the checker."""

    reason: str


Answer: TypeAlias = Verdict | Failure

UNUSABLE = Failure(
    "the answer is not true, false, a number from 0 to 1 or a list of quotes and positions"
)
OUTSIDE = Failure("a position is empty or outside the answer")
TOO_MANY = Failure(f"more than {MAX_SPANS} quotes and positions")
NOT_ASKED = Failure("not asked, the checker failed too often in a row")


class CheckerError(ValueError):
    """The checker could not be used at all; the message says why."""


def read_answer(value: object, text: str) -> Answer:
    """Turn what a checker gave about the answer ``text`` into a verdict."""
    raise NotImplementedError

"""What a checker may answer."""

from contextlib import suppress
from dataclasses import dataclass
from typing import TypeAlias

from rag_hallucination_detection_tester.core.spans import Quotes, Span, merge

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
    if isinstance(value, Failure):
        return value
    value = _plain(value)
    if isinstance(value, bool):
        return Verdict(1.0) if value else Verdict(0.0, ())
    if isinstance(value, int | float):
        # Not-a-number fails this comparison too.
        return Verdict(float(value)) if 0 <= value <= 1 else UNUSABLE
    if isinstance(value, list | tuple):
        return _read_list(value, text)
    return UNUSABLE


def read_place(value: object, text: str, quotes: Quotes) -> Span | Failure | None:
    """Read one quote or position of a list; ``None`` is a quote that is not in the text."""
    if isinstance(value, str):
        return quotes.find(value)
    if not isinstance(value, dict):
        return UNUSABLE
    start, end = _plain(value.get("start")), _plain(value.get("end"))
    # true and false are numbers in Python, but no positions.
    if isinstance(start, bool) or isinstance(end, bool):
        return UNUSABLE
    if not isinstance(start, int) or not isinstance(end, int):
        return UNUSABLE
    return (start, end) if 0 <= start < end <= len(text) else OUTSIDE


def _plain(value: object) -> object:
    """Ask a value of numpy or torch for what it holds."""
    item = getattr(value, "item", None)
    if callable(item):
        # If it cannot say, the value stays what it is: no answer.
        with suppress(Exception):
            return item()
    return value


def _read_list(values: list[object] | tuple[object, ...], text: str) -> Answer:
    if len(values) > MAX_SPANS:
        return TOO_MANY
    quotes = Quotes(text)
    spans: list[Span] = []
    lost = 0
    for value in values:
        place = read_place(value, text, quotes)
        if isinstance(place, Failure):
            return place
        if place is None:
            lost += 1
        else:
            spans.append(place)
    return Verdict(1.0 if values else 0.0, merge(spans), lost)

"""Places in a text: ``(start, end)`` in characters, the end not included."""

from collections.abc import Iterable, Sequence
from typing import TypeAlias

Span: TypeAlias = tuple[int, int]


def merge(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Sort the spans and join those that overlap or touch."""
    raise NotImplementedError


def length(spans: Iterable[Span]) -> int:
    """Count the characters of merged spans."""
    raise NotImplementedError


def overlap(first: Sequence[Span], second: Sequence[Span]) -> int:
    """Count the characters that two merged lists share."""
    raise NotImplementedError


class Quotes:
    """Finds quotes in one text; the text is prepared only once."""

    def __init__(self, text: str) -> None:
        """Keep the text."""
        raise NotImplementedError

    def find(self, quote: str) -> Span | None:
        """Give the first exact place, else the first one without regard to case and blanks."""
        raise NotImplementedError

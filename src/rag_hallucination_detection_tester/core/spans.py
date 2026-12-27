"""Places in a text: ``(start, end)`` in characters, the end not included."""

from collections.abc import Iterable, Sequence
from typing import TypeAlias

Span: TypeAlias = tuple[int, int]


def merge(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Sort the spans and join those that overlap or touch."""
    joined: list[Span] = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return tuple(joined)


def length(spans: Iterable[Span]) -> int:
    """Count the characters of merged spans."""
    return sum(end - start for start, end in spans)


def overlap(first: Sequence[Span], second: Sequence[Span]) -> int:
    """Count the characters that two merged lists share."""
    shared = one = two = 0
    while one < len(first) and two < len(second):
        (start, end), (other_start, other_end) = first[one], second[two]
        shared += max(0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            one += 1
        else:
            two += 1
    return shared


class Quotes:
    """Finds quotes in one text; the text is prepared only once."""

    def __init__(self, text: str) -> None:
        """Keep the text."""
        self.text = text
        # The text without case and with every run of blanks as one blank, and for each of its
        # characters the place it comes from. Made for the first quote that needs it.
        self.folded: tuple[str, list[int]] | None = None

    def find(self, quote: str) -> Span | None:
        """Give the first exact place, else the first one without regard to case and blanks."""
        if not quote.strip():
            return None
        start = self.text.find(quote)
        if start >= 0:
            return start, start + len(quote)
        if self.folded is None:
            self.folded = _fold(self.text)
        folded, places = self.folded
        wanted = " ".join(quote.split()).casefold()
        start = folded.find(wanted)
        if start < 0:
            return None
        return places[start], places[start + len(wanted) - 1] + 1


def _fold(text: str) -> tuple[str, list[int]]:
    characters: list[str] = []
    places: list[int] = []
    blank = False
    for place, character in enumerate(text):
        if character.isspace():
            if not blank:
                characters.append(" ")
                places.append(place)
            blank = True
            continue
        blank = False
        # One character may become several ("sharp s" becomes "ss").
        for folded in character.casefold():
            characters.append(folded)
            places.append(place)
    return "".join(characters), places

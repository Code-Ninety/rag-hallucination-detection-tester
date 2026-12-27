"""Checkers without a model, to compare with. Each gives the places it takes for made up."""

import re
from collections.abc import Callable

Position = dict[str, int]
Baseline = Callable[[str, str, str], list[Position]]

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
WORD = re.compile(r"[^\W_]+")
BLANKS = re.compile(r"\s+")
SENTENCE_ENDS = (".", "!", "?")


def everything(context: str, question: str, answer: str) -> list[Position]:
    """Mark the whole answer."""
    del context, question  # every checker is given them
    return [{"start": 0, "end": len(answer)}]


def numbers(context: str, question: str, answer: str) -> list[Position]:
    """Mark the numbers that are not in context or question."""
    known = {_plain(number) for text in (context, question) for number in NUMBER.findall(text)}
    return [
        {"start": found.start(), "end": found.end()}
        for found in NUMBER.finditer(answer)
        if _plain(found.group()) not in known
    ]


def words(context: str, question: str, answer: str) -> list[Position]:
    """Mark the sentences of which at least half of the words are not in context or question."""
    known = {*_words(context), *_words(question)}
    # Each run of blanks is looked at once, with the one character before it.
    cuts = [
        gap.span()
        for gap in BLANKS.finditer(answer)
        if "\n" in gap.group() or (gap.start() and answer[gap.start() - 1] in SENTENCE_ENDS)
    ]
    places = []
    start = 0
    for end, after in [*cuts, (len(answer), len(answer))]:
        piece = answer[start:end]
        used = _words(piece)
        if used and 2 * sum(word not in known for word in used) >= len(used):
            first = start + len(piece) - len(piece.lstrip())
            places.append({"start": first, "end": start + len(piece.rstrip())})
        start = after
    return places


def _plain(number: str) -> str:
    return number.replace(",", "")


def _words(text: str) -> list[str]:
    return [word.lower() for word in WORD.findall(text)]


BASELINES: dict[str, Baseline] = {"everything": everything, "numbers": numbers, "words": words}

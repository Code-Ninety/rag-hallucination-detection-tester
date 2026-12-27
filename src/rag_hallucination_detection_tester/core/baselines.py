"""Checkers without a model, to compare with. Each gives the places it takes for made up."""

from collections.abc import Callable

Position = dict[str, int]
Baseline = Callable[[str, str, str], list[Position]]


def everything(context: str, question: str, answer: str) -> list[Position]:
    """Mark the whole answer."""
    raise NotImplementedError


def numbers(context: str, question: str, answer: str) -> list[Position]:
    """Mark the numbers that are not in context or question."""
    raise NotImplementedError


def words(context: str, question: str, answer: str) -> list[Position]:
    """Mark the sentences of which at least half of the words are not in context or question."""
    raise NotImplementedError


BASELINES: dict[str, Baseline] = {"everything": everything, "numbers": numbers, "words": words}

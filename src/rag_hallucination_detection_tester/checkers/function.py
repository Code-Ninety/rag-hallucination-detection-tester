"""A checker that is a Python function."""

from collections.abc import Callable, Sequence
from typing import TypeAlias

from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case

Function: TypeAlias = Callable[[str, str, str], object]


def find_function(name: str) -> Function:
    """Import ``module:function``, also from the current folder."""
    raise NotImplementedError


def ask_function(check: Function, cases: Sequence[Case]) -> list[Answer]:
    """Ask about one case after the other."""
    raise NotImplementedError

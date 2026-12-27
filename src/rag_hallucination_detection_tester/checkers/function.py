"""A checker that is a Python function."""

import importlib
import sys
from collections.abc import Callable, Sequence
from typing import TypeAlias

from rag_hallucination_detection_tester.checkers import STOP_AFTER
from rag_hallucination_detection_tester.core.answers import (
    NOT_ASKED,
    Answer,
    CheckerError,
    Failure,
    read_answer,
)
from rag_hallucination_detection_tester.core.cases import Case

Function: TypeAlias = Callable[[str, str, str], object]


def find_function(name: str) -> Function:
    """Import ``module:function``, also from the current folder."""
    module_name, _, path = name.partition(":")
    if not module_name or not path:
        raise CheckerError("Write the function as module:function")
    if "" not in sys.path:
        sys.path.insert(0, "")
    try:
        found: object = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # A module that is missing inside the named one is a fault of that one.
        if error.name and f"{module_name}.".startswith(f"{error.name}."):
            raise CheckerError(f"There is no module {module_name}") from None
        raise CheckerError(
            f"{module_name} needs the module {error.name}, which is not installed"
        ) from error
    except KeyboardInterrupt:
        raise
    except BaseException as error:
        raise CheckerError(f"{module_name}: {type(error).__name__}") from error
    for part in path.split("."):
        found = None if part.startswith("__") else getattr(found, part, None)
    if not callable(found):
        raise CheckerError(f"{module_name} has no function {path}")
    return found


def ask_function(check: Function, cases: Sequence[Case]) -> list[Answer]:
    """Ask about one case after the other."""
    answers: list[Answer] = []
    failures = 0
    for case in cases:
        if failures >= STOP_AFTER:
            answers.append(NOT_ASKED)
            continue
        try:
            answer = read_answer(check(case.context, case.question, case.answer), case.answer)
        # Whatever it raises is no answer, also SystemExit: a checker must not end the test,
        # least of all with exit code 0. Only Ctrl+C goes through.
        except BaseException as error:
            if isinstance(error, KeyboardInterrupt):
                raise
            answer = Failure(f"raised {type(error).__name__}")
        failures = failures + 1 if isinstance(answer, Failure) else 0
        answers.append(answer)
    return answers

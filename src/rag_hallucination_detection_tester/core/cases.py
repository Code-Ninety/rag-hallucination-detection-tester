"""The cases a checker is tested with."""

import json
import re
from codecs import BOM_UTF8
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from rag_hallucination_detection_tester.core.answers import (
    MAX_SPANS,
    TOO_MANY,
    UNUSABLE,
    read_place,
)
from rag_hallucination_detection_tester.core.spans import Quotes

TASK = re.compile(r"[A-Za-z0-9._-]{1,40}")
NOT_A_LIST = '"made_up" is not true, false or a list'
MAX_CASES = 100_000
MAX_TEXT = 1_000_000


@dataclass(frozen=True, slots=True)
class Mark:
    """A place in the answer that people marked. RAGTruth gives a kind and mostly a note."""

    start: int
    end: int
    kind: str = ""
    note: str = ""
    implicit_true: bool = False


@dataclass(frozen=True, slots=True)
class Case:
    """An answer of a RAG system, with what it was given and what is made up in it."""

    id: str
    task: str
    context: str
    question: str
    answer: str
    made_up: bool
    marks: tuple[Mark, ...] = ()


def turn(case_id: str) -> bytes:
    """Give the SHA-256 of the id: cases are asked, sampled and shown in this order."""
    # A file name may hold half a character, which plain UTF-8 refuses.
    return sha256(case_id.encode(errors="surrogatepass")).digest()


def parse_cases(content: bytes, name: str) -> list[Case]:
    """Read JSON lines; ``name`` starts the ids. ``ValueError`` names the line."""
    cases: list[Case] = []
    # Only a line feed ends a line: JSON allows other line ends inside a text. Read one by one, as
    # a list of 50 million empty lines would take half a gigabyte.
    for number, line in enumerate(BytesIO(content.removeprefix(BOM_UTF8)), start=1):
        if not line.strip():
            continue
        if len(cases) == MAX_CASES:
            raise ValueError(f"there are more than {MAX_CASES} cases")
        try:
            cases.append(_read_line(line, f"{name}:{number}"))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    if not cases:
        raise ValueError("there are no cases")
    return cases


def sample(cases: list[Case], limit: int) -> list[Case]:
    """Keep the first ``limit`` of each task by the SHA-256 of the id, in the order given."""
    taken: dict[str, int] = {}
    chosen: set[str] = set()
    for case in sorted(cases, key=lambda case: turn(case.id)):
        if taken.get(case.task, 0) < limit:
            taken[case.task] = taken.get(case.task, 0) + 1
            chosen.add(case.id)
    return [case for case in cases if case.id in chosen]


def _read_line(line: bytes, case_id: str) -> Case:
    try:
        # Decoded here: json would take other encodings than UTF-8 too.
        found = json.loads(line.decode())
    except UnicodeDecodeError:
        raise ValueError("this is not UTF-8 text") from None
    except (ValueError, RecursionError):
        raise ValueError("this is not JSON") from None
    match found:
        case dict():
            return _read_case(found, case_id)
        case _:
            raise ValueError("this is not a JSON object")


def _read_case(found: dict[str, object], case_id: str) -> Case:
    context = _read_text(found, "context")
    answer = _read_text(found, "answer")
    if not answer:
        raise ValueError('"answer" is empty')
    question = _read_text(found, "question") if "question" in found else ""
    task = found.get("task", "own")
    # "all" is the name of the row that sums up.
    if not isinstance(task, str) or not TASK.fullmatch(task) or task == "all":
        raise ValueError('"task" is not a name we can use')
    made_up, marks = _read_made_up(found.get("made_up"), answer)
    return Case(case_id, task, context, question, answer, made_up, marks)


def _read_text(found: dict[str, object], field: str) -> str:
    match found.get(field):
        case str(value) if len(value) <= MAX_TEXT:
            return value
        case str():
            raise ValueError(f'"{field}" is longer than {MAX_TEXT} characters')
        case _:
            raise ValueError(f'"{field}" is not a text')


def _read_made_up(value: object, answer: str) -> tuple[bool, tuple[Mark, ...]]:
    match value:
        case bool():
            return value, ()
        case list() if len(value) > MAX_SPANS:
            raise ValueError(f'"made_up": {TOO_MANY.reason}')
        case list():
            marks = _read_marks(value, answer)
            return bool(marks), marks
        case _:
            raise ValueError(NOT_A_LIST)


def _read_marks(items: list[object], answer: str) -> tuple[Mark, ...]:
    """Read one place at a time: the marks stay as they are written, not sorted and joined."""
    quotes = Quotes(answer)
    marks = []
    for item in items:
        match read_place(item, answer, quotes):
            case (start, end):
                marks.append(Mark(start, end))
            case None:
                raise ValueError('a quote in "made_up" is not in the answer')
            case failure if failure == UNUSABLE:
                raise ValueError(NOT_A_LIST)
            case failure:
                raise ValueError(f'"made_up": {failure.reason}')
    return tuple(marks)

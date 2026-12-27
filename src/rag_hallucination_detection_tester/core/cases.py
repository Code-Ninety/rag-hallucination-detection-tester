"""The cases a checker is tested with."""

from dataclasses import dataclass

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
    raise NotImplementedError


def parse_cases(content: bytes, name: str) -> list[Case]:
    """Read JSON lines; ``name`` starts the ids. ``ValueError`` names the line."""
    raise NotImplementedError


def sample(cases: list[Case], limit: int) -> list[Case]:
    """Keep the first ``limit`` of each task by the SHA-256 of the id, in the order given."""
    raise NotImplementedError

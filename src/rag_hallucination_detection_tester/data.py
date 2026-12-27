"""Gets the cases: RAGTruth, or a file of your own."""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from rag_hallucination_detection_tester.core.cases import Case

COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
SITE = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{COMMIT}/dataset/"
MAX_FILE = 50_000_000


@dataclass(frozen=True, slots=True)
class Source:
    """A file of RAGTruth and what it has to be."""

    name: str
    size: int
    sha256: str


RESPONSES = Source(
    "response.jsonl",
    21_458_735,
    "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
)
SOURCES = Source(
    "source_info.jsonl",
    15_117_971,
    "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
)


def silent(_: str) -> None:
    """Say nothing."""


def folder() -> Path:
    """Say where the files of RAGTruth are kept."""
    raise NotImplementedError


def get(source: Source, say: Callable[[str], None] = silent) -> bytes:
    """Read the file, or fetch it first; only the right content is ever given."""
    raise NotImplementedError


def load_cases(
    split: str = "test",
    *,
    tasks: Collection[str] = (),
    any_quality: bool = False,
    limit: int | None = None,
    say: Callable[[str], None] = silent,
) -> list[Case]:
    """Give the cases of RAGTruth, of all tasks if none is named."""
    raise NotImplementedError


def load_file(path: str | Path, limit: int | None = None) -> list[Case]:
    """Read a file of your own; ``ValueError`` names the file and the line."""
    raise NotImplementedError

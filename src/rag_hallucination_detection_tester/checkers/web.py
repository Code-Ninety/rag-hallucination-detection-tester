"""A checker behind a web address."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case

FIELDS = ("context", "question", "answer")


@dataclass(frozen=True, slots=True)
class Address:
    """Where and how to ask. The values of ``headers`` are secrets and are never shown.

    ``fields`` gives the names under which context, question and answer are sent.
    """

    url: str
    fields: tuple[str, str, str] = FIELDS
    answer_field: str = "made_up"
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Refuse an address that is not usable or not safe."""
        raise NotImplementedError


def ask_web(
    address: Address, cases: Sequence[Case], *, timeout: float, parallel: int
) -> list[Answer]:
    """Ask with one POST request for every case."""
    raise NotImplementedError

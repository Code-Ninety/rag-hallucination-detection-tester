"""Reads the two files of RAGTruth."""

from rag_hallucination_detection_tester.core.cases import Case

TASKS = ("qa", "summary", "data2txt")
SPLITS = ("test", "train")


def read_ragtruth(
    responses: bytes, sources: bytes, *, split: str = "test", any_quality: bool = False
) -> list[Case]:
    """Give the cases of a split in the order of the file."""
    raise NotImplementedError

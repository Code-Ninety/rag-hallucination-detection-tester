"""Reads the two files of RAGTruth."""

import json
from typing import Any

from rag_hallucination_detection_tester.core.cases import Case, Mark

TASKS = ("qa", "summary", "data2txt")
SPLITS = ("test", "train")
# The names of the authors and ours.
NAMES = {"QA": "qa", "Summary": "summary", "Data2txt": "data2txt"}


def read_ragtruth(
    responses: bytes, sources: bytes, *, split: str = "test", any_quality: bool = False
) -> list[Case]:
    """Give the cases of a split in the order of the file."""
    by_id = {source["source_id"]: source for source in _lines(sources)}
    cases = []
    for found in _lines(responses):
        if found["split"] != split or not (any_quality or found["quality"] == "good"):
            continue
        source = by_id[found["source_id"]]
        marks = tuple(
            Mark(
                label["start"],
                label["end"],
                label["label_type"],
                label["meta"],
                label["implicit_true"],
            )
            for label in found["labels"]
        )
        context, question = _parts(source)
        task = NAMES[source["task_type"]]
        answer = found["response"]
        cases.append(Case(found["id"], task, context, question, answer, bool(marks), marks))
    return cases


def _lines(content: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in content.split(b"\n") if line]


def _parts(source: dict[str, Any]) -> tuple[str, str]:
    """Give context and question, as the prompt of the source holds them."""
    info = source["source_info"]
    if source["task_type"] == "QA":
        return info["passages"], info["question"]
    prompt = source["prompt"].split("\n")
    if source["task_type"] == "Summary":
        return info, prompt[0]
    return json.dumps(info, ensure_ascii=False), prompt[1].removesuffix(" Structured data:")

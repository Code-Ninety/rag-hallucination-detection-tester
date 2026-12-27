"""Counts the expected results a second time, with none of the code of the package.

``python scripts/reference.py <folder with the two files of RAGTruth>`` prints what
``tests/key/expected.json`` holds. Slow and simple on purpose: characters are counted in sets.
"""

import json
import re
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

sys.path.insert(0, "tests")
from played.quotes import quotes

Spans = list[tuple[int, int]]
Checker = Callable[[str, str, str], Spans]
NAMES = {"QA": "qa", "Summary": "summary", "Data2txt": "data2txt"}
KINDS = ("Evident Conflict", "Subtle Conflict", "Evident Baseless Info", "Subtle Baseless Info")
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def lines(file: Path) -> list[dict[str, Any]]:
    """Read JSON lines."""
    return [json.loads(line) for line in file.read_text("utf-8").split("\n") if line]


def parts(source: dict[str, Any]) -> tuple[str, str]:
    """Give context and question of a source."""
    info, prompt = source["source_info"], source["prompt"].split("\n")
    if source["task_type"] == "QA":
        return info["passages"], info["question"]
    if source["task_type"] == "Summary":
        return info, prompt[0]
    return json.dumps(info, ensure_ascii=False), prompt[1].removesuffix(" Structured data:")


def everything(_context: str, _question: str, answer: str) -> Spans:
    """Mark the whole answer."""
    return [(0, len(answer))]


def numbers(context: str, question: str, answer: str) -> Spans:
    """Mark numbers that are not in context or question."""
    known = {n.replace(",", "") for text in (context, question) for n in NUMBER.findall(text)}
    found = NUMBER.finditer(answer)
    return [n.span() for n in found if n.group().replace(",", "") not in known]


def words(context: str, question: str, answer: str) -> Spans:
    """Mark sentences of which at least half of the words are new."""

    def low(text: str) -> list[str]:
        return [word.lower() for word in re.findall(r"[^\W_]+", text)]

    known = {*low(context), *low(question)}
    cuts = [
        gap.span()
        for gap in re.finditer(r"\s+", answer)
        if "\n" in gap.group() or answer[: gap.start()].endswith((".", "!", "?"))
    ]
    found, start = [], 0
    for end, after in [*cuts, (len(answer), len(answer))]:
        piece = answer[start:end]
        used = low(piece)
        if used and 2 * sum(word not in known for word in used) >= len(used):
            found.append((start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())))
        start = after
    return found


def played(seed: int) -> Checker:
    """Give the places of the pieces that the played checker quotes."""

    def check(_context: str, _question: str, answer: str) -> Spans:
        return [(answer.index(q), answer.index(q) + len(q)) for q in quotes(answer, seed)]

    return check


def count(cases: list[dict[str, Any]], check: Checker) -> dict[str, Any]:
    """Count answers and characters for each task, and found answers for each kind."""
    rows = {name: [0] * 7 for name in (*NAMES.values(), "all")}
    kinds = {kind: [0, 0] for kind in KINDS}
    for case in cases:
        spans, labels = check(case["context"], case["question"], case["answer"]), case["labels"]
        flagged = {place for start, end in spans for place in range(start, end)}
        marked = {place for lab in labels for place in range(lab["start"], lab["end"])}
        yes, no = bool(labels), bool(spans)
        numbers_of_case = (1, yes, no, yes and no, len(marked), len(flagged), len(marked & flagged))
        for name in (case["task"], "all"):
            rows[name] = [a + b for a, b in zip(rows[name], numbers_of_case, strict=True)]
        for kind in {label["label_type"] for label in labels}:
            kinds[kind] = [kinds[kind][0] + 1, kinds[kind][1] + no]
    return {"rows": rows, "kinds": kinds}


def main(folder: Path) -> None:
    """Print the expected results as JSON."""
    sources = {source["source_id"]: source for source in lines(folder / "source_info.jsonl")}
    cases: dict[str, list[dict[str, Any]]] = {}
    for found in lines(folder / "response.jsonl"):
        source = sources[found["source_id"]]
        context, question = parts(source)
        case = {
            "id": found["id"],
            "task": NAMES[source["task_type"]],
            "context": context,
            "question": question,
            "answer": found["response"],
            "labels": found["labels"],
        }
        cases.setdefault(f"{found['split']}/any", []).append(case)
        if found["quality"] == "good":
            cases.setdefault(found["split"], []).append(case)
    result: dict[str, Any] = {"cases": {}, "checkers": {}}
    for name, chosen in sorted(cases.items()):
        digest = sha256()
        for case in chosen:
            keys = ("start", "end", "label_type", "meta", "implicit_true")
            marks = [[label[key] for key in keys] for label in case["labels"]]
            row = [case[key] for key in ("id", "task", "context", "question", "answer")]
            digest.update(json.dumps([*row, marks]).encode() + b"\n")
        result["cases"][name] = {"answers": len(chosen), "sha256": digest.hexdigest()}
    checkers: dict[str, Checker] = {"everything": everything, "numbers": numbers, "words": words}
    checkers |= {f"quotes-{seed}": played(seed) for seed in (1, 2)}
    for name in ("test", "test/any", "train"):
        for checker, check in checkers.items():
            result["checkers"][f"{name}/{checker}"] = count(cases[name], check)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Gets the cases: RAGTruth, or a file of your own."""

import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Collection
from dataclasses import dataclass
from hashlib import sha256
from http import HTTPStatus
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError

from rag_hallucination_detection_tester.core.cases import Case, parse_cases, sample
from rag_hallucination_detection_tester.core.ragtruth import SPLITS, TASKS, read_ragtruth

COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
SITE = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{COMMIT}/dataset/"
WHICH = f"the file of RAGTruth at commit {COMMIT[:8]}"
FAULT = HTTPStatus.INTERNAL_SERVER_ERROR  # from here on it is the fault of the server
TIMEOUT = 60  # seconds without a byte
PAUSES = (2, 5, 15)  # seconds before asking a busy server again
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
    named = os.environ.get("RAGTRUTH_DIR")
    if named:
        return Path(named)
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    local = os.environ.get("LOCALAPPDATA")
    if sys.platform == "win32" and local:
        cache = Path(local)
    elif not cache.is_absolute():
        cache = Path.home() / ".cache"
    return cache / "rag-hallucination-detection-tester" / f"ragtruth-{COMMIT[:8]}"


def get(source: Source, say: Callable[[str], None] = silent) -> bytes:
    """Read the file, or fetch it first; only the right content is ever given."""
    file = folder() / source.name
    try:
        with file.open("rb") as found:
            content = found.read(source.size + 1)
    except FileNotFoundError:
        return _fetch(source, file, say)
    if not _is_right(source, content):
        raise ValueError(f"{file} is not {WHICH}. Delete it to fetch it again")
    return content


def load_cases(
    split: str = "test",
    *,
    tasks: Collection[str] = (),
    any_quality: bool = False,
    limit: int | None = None,
    say: Callable[[str], None] = silent,
) -> list[Case]:
    """Give the cases of RAGTruth, of all tasks if none is named."""
    if split not in SPLITS:
        raise ValueError(f"There is no split {split}. There are: {', '.join(SPLITS)}")
    for task in tasks:
        if task not in TASKS:
            raise ValueError(f"There is no task {task}. There are: {', '.join(TASKS)}")
    responses, sources = get(RESPONSES, say), get(SOURCES, say)
    cases = read_ragtruth(responses, sources, split=split, any_quality=any_quality)
    if tasks:
        cases = [case for case in cases if case.task in tasks]
    return cases if limit is None else sample(cases, limit)


def load_file(path: str | Path, limit: int | None = None) -> list[Case]:
    """Read a file of your own; ``ValueError`` names the file and the line."""
    file = Path(path)
    with file.open("rb") as found:
        content = found.read(MAX_FILE + 1)
    if len(content) > MAX_FILE:
        raise ValueError(f"{path}: this is larger than {MAX_FILE} bytes")
    try:
        cases = parse_cases(content, file.name.removesuffix(".jsonl"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return cases if limit is None else sample(cases, limit)


def _is_right(source: Source, content: bytes) -> bool:
    return len(content) == source.size and sha256(content).hexdigest() == source.sha256


def _fetch(source: Source, file: Path, say: Callable[[str], None]) -> bytes:
    megabytes = f"{source.size / 1_000_000:.0f} MB"
    say(f"Fetching {source.name} ({megabytes}) from raw.githubusercontent.com to {file.parent}")
    # Before the fetch: a folder that cannot be made is found before 36 MB are asked for.
    file.parent.mkdir(parents=True, exist_ok=True)
    try:
        content = _ask(source)
    except URLError as error:
        raise ValueError(f"Could not fetch {source.name}: {error.reason}") from None
    except (OSError, HTTPException) as error:
        raise ValueError(f"Could not fetch {source.name}: {error}") from None
    if not _is_right(source, content):
        raise ValueError(f"Could not fetch {source.name}: it is not {WHICH}")
    _keep(file, content)
    return content


def _ask(source: Source) -> bytes:
    """Ask for the file, and again when the server says that it is busy."""
    for pause in PAUSES:
        try:
            return _read(source)
        except HTTPError as error:
            if error.code != HTTPStatus.TOO_MANY_REQUESTS and error.code < FAULT:
                raise
            sleep(pause)
    return _read(source)


def _read(source: Source) -> bytes:
    try:
        with urllib.request.urlopen(  # noqa: S310 - a fixed https address
            SITE + source.name, timeout=TIMEOUT
        ) as response:
            # One byte more than the file has shows that it is not the file.
            content: bytes = response.read(source.size + 1)
            return content
    except HTTPError as error:
        # The error holds the connection.
        error.close()
        raise


def _keep(file: Path, content: bytes) -> None:
    """Write beside the place and move there, so that no half file is ever read."""
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as written:
        beside = Path(written.name)
    try:
        beside.write_bytes(content)
        beside.replace(file)
    finally:
        beside.unlink(missing_ok=True)

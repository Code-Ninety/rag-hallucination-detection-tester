import io
import json
import sys
import urllib.request
from collections.abc import Callable
from hashlib import sha256
from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from rag_hallucination_detection_tester import Case, data, load_cases, load_file
from rag_hallucination_detection_tester.data import SITE, Source, folder, get

CONTENT = b"played\n"
PLAYED = Source("played.jsonl", len(CONTENT), sha256(CONTENT).hexdigest())


class Site:
    """Stands in for the network."""

    def __init__(self, content: bytes | OSError) -> None:
        self.content = content
        self.asked: list[str] = []

    def __call__(self, request: Any, *_: object, **__: object) -> io.BytesIO:  # noqa: ANN401 - text or request
        self.asked.append(request if isinstance(request, str) else request.full_url)
        if isinstance(self.content, OSError):
            raise self.content
        return io.BytesIO(self.content)


class Endless(io.BytesIO):
    """Remembers how far it was read when it is closed."""

    read_until = 0

    def close(self) -> None:
        if not self.closed:
            self.read_until = self.tell()
        super().close()


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[bytes | OSError], Site]:
    monkeypatch.setenv("RAGTRUTH_DIR", str(tmp_path / "new" / "folder"))

    def play(content: bytes | OSError) -> Site:
        played = Site(content)
        monkeypatch.setattr(urllib.request, "urlopen", played)
        return played

    return play


def test_fetches_a_file_once(site: Callable[[bytes | OSError], Site]) -> None:
    played = site(CONTENT)
    said: list[str] = []
    assert get(PLAYED, said.append) == get(PLAYED, said.append) == CONTENT
    assert played.asked == [SITE + "played.jsonl"]
    assert said == [f"Fetching played.jsonl (0 MB) from raw.githubusercontent.com to {folder()}"]
    assert [file.name for file in folder().iterdir()] == ["played.jsonl"]


@pytest.mark.parametrize("content", [b"", b"player\n", CONTENT + b"x", CONTENT * 1000])
def test_a_wrong_file_is_never_kept(
    content: bytes, site: Callable[[bytes | OSError], Site]
) -> None:
    site(content)
    with pytest.raises(ValueError) as error:  # noqa: PT011 - the whole message is compared
        get(PLAYED)
    assert str(error.value) == (
        "Could not fetch played.jsonl: it is not the file of RAGTruth at commit c103204b"
    )
    assert list(folder().iterdir()) == []


def test_reads_no_more_than_the_file_has(
    site: Callable[[bytes | OSError], Site], monkeypatch: pytest.MonkeyPatch
) -> None:
    site(b"")
    endless = Endless(CONTENT * 100_000)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: endless)
    with pytest.raises(ValueError, match="Could not fetch"):
        get(PLAYED)
    assert (endless.read_until, endless.closed) == (len(CONTENT) + 1, True)


def test_a_changed_file_is_neither_read_nor_overwritten(
    site: Callable[[bytes | OSError], Site],
) -> None:
    played = site(CONTENT)
    folder().mkdir(parents=True)
    file = folder() / "played.jsonl"
    file.write_bytes(b"mine")
    with pytest.raises(ValueError) as error:  # noqa: PT011 - the whole message is compared
        get(PLAYED)
    assert str(error.value) == (
        f"{file} is not the file of RAGTruth at commit c103204b. Delete it to fetch it again"
    )
    assert (played.asked, file.read_bytes()) == ([], b"mine")


@pytest.mark.parametrize("problem", [URLError("no route"), TimeoutError("timed out")])
def test_no_network(problem: OSError, site: Callable[[bytes | OSError], Site]) -> None:
    site(problem)
    with pytest.raises(ValueError, match=r"^Could not fetch played\.jsonl: (no route|timed out)$"):
        get(PLAYED)


@pytest.mark.parametrize(("code", "times"), [(503, 4), (429, 4), (404, 1)])
def test_a_busy_server_is_asked_again(
    code: int, times: int, site: Callable[[bytes | OSError], Site], monkeypatch: pytest.MonkeyPatch
) -> None:
    waited: list[float] = []
    monkeypatch.setattr(data, "sleep", waited.append)
    held = BytesIO()
    played = site(HTTPError(SITE, code, "busy", HTTPMessage(), held))
    with pytest.raises(ValueError, match=r"^Could not fetch played\.jsonl: busy$"):
        get(PLAYED)
    assert (len(played.asked), waited) == (times, [2, 5, 15][: times - 1])
    assert held.closed


def test_a_busy_server_that_recovers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAGTRUTH_DIR", str(tmp_path))
    monkeypatch.setattr(data, "sleep", lambda _: None)
    answers = [Site(HTTPError(SITE, 503, "busy", HTTPMessage(), BytesIO())), Site(CONTENT)]

    def ask(request: Any, **options: Any) -> io.BytesIO:  # noqa: ANN401 - as urlopen
        return answers.pop(0)(request, **options)

    monkeypatch.setattr(urllib.request, "urlopen", ask)
    assert get(PLAYED) == CONTENT


def test_where_the_files_are_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    end = Path("rag-hallucination-detection-tester", "ragtruth-c103204b")
    monkeypatch.setenv("RAGTRUTH_DIR", str(tmp_path))
    assert folder() == tmp_path
    monkeypatch.delenv("RAGTRUTH_DIR")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert folder() == tmp_path / "cache" / end
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for value in ("", "relative"):
        monkeypatch.setenv("XDG_CACHE_HOME", value)
        assert folder() == tmp_path / ".cache" / end
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert folder() == tmp_path / "local" / end


def test_the_cases_of_ragtruth(ragtruth: list[Case]) -> None:
    assert len(ragtruth) == 2675
    some = load_cases(tasks=("qa",), limit=50)
    assert ({case.task for case in some}, len(some)) == ({"qa"}, 50)
    assert set(some) < set(ragtruth)
    assert len(load_cases(limit=10)) == 30
    assert len(load_cases("test", tasks=["qa", "summary"], any_quality=True)) == 1800


def test_unknown_names_are_told() -> None:
    with pytest.raises(ValueError, match=r"^There is no task x\. There are: qa, summary, data2txt"):
        load_cases(tasks=["x"])
    with pytest.raises(ValueError, match=r"^There is no split dev\. There are: test, train$"):
        load_cases("dev")


def test_a_file_of_your_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "mine.v2.jsonl"
    line = json.dumps({"context": "c", "answer": "a", "made_up": True})
    file.write_text(f"{line}\n{line}\n{line}", "utf-8")
    assert [case.id for case in load_file(file)] == ["mine.v2:1", "mine.v2:2", "mine.v2:3"]
    assert len(load_file(str(file), limit=2)) == 2
    file.write_text("{", "utf-8")
    with pytest.raises(ValueError, match=r"mine\.v2\.jsonl: line 1: this is not JSON$"):
        load_file(file)
    monkeypatch.setattr(data, "MAX_FILE", 5)
    file.write_text(line, "utf-8")
    with pytest.raises(ValueError, match=r"mine\.v2\.jsonl: this is larger than 5 bytes$"):
        load_file(file)
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "gone.jsonl")

import json
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from rag_hallucination_detection_tester import Answer, Case, Failure, Verdict
from rag_hallucination_detection_tester.checkers.web import Address, ask_web
from rag_hallucination_detection_tester.core.answers import (
    NOT_ASKED,
    UNUSABLE,
    CheckerError,
)

Reply = tuple[int, dict[str, str], bytes]


class Played(ThreadingHTTPServer):
    """A checker on this computer. ``reply`` says what it answers."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.reply: Callable[[dict[str, Any]], Reply] = lambda _: (200, {}, b'{"made_up": true}')
        self.requests: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
        self.drip = False
        self.url = f"http://127.0.0.1:{self.server_port}/check?v=1"


class Handler(BaseHTTPRequestHandler):
    server: Played

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.requests.append((self.command, self.path, headers, body))
        status, more, content = self.server.reply(body)
        try:
            self.send_response(status)
            for name, value in more.items():
                self.send_header(name, value)
            self.end_headers()
            for byte in content if self.server.drip else ():
                self.wfile.write(bytes([byte]))
                self.wfile.flush()
                time.sleep(0.2)
            if not self.server.drip:
                self.wfile.write(content)
        except OSError:
            pass  # the client has gone, as it should

    def do_GET(self) -> None:
        self.server.requests.append((self.command, self.path, {}, {}))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *_: object) -> None:
        """Print nothing."""


@pytest.fixture
def played() -> Iterator[Played]:
    server = Played()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def ask(address: Address, *texts: str, timeout: float = 10, parallel: int = 1) -> list[Answer]:
    cases = [Case(text, "t", "c", "why?", text, made_up=False) for text in texts]
    return ask_web(address, cases, timeout=timeout, parallel=parallel)


def test_asks_with_one_request_for_each_text(played: Played) -> None:
    played.reply = lambda body: (
        200,
        {},
        json.dumps({"made_up": body["answer"] == "\u00e9"}).encode(),
    )
    assert ask(Address(played.url), "\u00e9", "b") == [Verdict(1.0), Verdict(0.0, ())]
    command, path, headers, body = played.requests[0]
    assert (command, path, body) == (
        "POST",
        "/check?v=1",
        {"context": "c", "question": "why?", "answer": "\u00e9"},
    )
    assert headers["content-type"] == "application/json"


def test_fits_an_address_that_uses_other_fields(played: Played) -> None:
    played.reply = lambda _: (200, {}, b'{"result": [{"score": 0.75}]}')
    address = Address(
        played.url,
        ("documents", "query", "answer"),
        "result.0.score",
        {"Authorization": "Bearer k"},
    )
    assert ask(address, "a") == [Verdict(0.75)]
    assert played.requests[0][2]["authorization"] == "Bearer k"
    assert played.requests[0][3] == {"documents": "c", "query": "why?", "answer": "a"}


def test_takes_what_other_checkers_answer(played: Played) -> None:
    played.reply = lambda _: (200, {}, b'{"made_up": [{"start": 1, "end": 3, "score": 1}, "A"]}')
    assert ask(Address(played.url), "abcd") == [Verdict(1.0, ((0, 3),))]


@pytest.mark.parametrize("names", [("a", "a", "b"), ("", "a", "b")])
def test_refuses_names_of_fields(names: tuple[str, str, str]) -> None:
    with pytest.raises(CheckerError, match=r"^The three fields need three different names$"):
        Address("http://localhost/", names)


def test_answers_come_back_in_order(played: Played) -> None:
    def reply(body: dict[str, Any]) -> Reply:
        time.sleep(0.05 if int(body["answer"]) % 3 == 0 else 0)
        return 200, {}, json.dumps({"made_up": int(body["answer"]) / 100}).encode()

    played.reply = reply
    texts = [str(n) for n in range(40)]
    assert ask(Address(played.url), *texts, parallel=8) == [Verdict(n / 100) for n in range(40)]


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ((503, {}, b'{"made_up": true}'), "HTTP 503"),
        ((404, {}, b"secret"), "HTTP 404"),
        ((200, {}, b"<html>secret"), "the answer is not JSON"),
        ((200, {}, b"\xff"), "the answer is not JSON"),
        ((200, {}, b"[" * 200_000), "the answer is not JSON"),
        ((200, {}, b'{"flagged": true}'), "the answer has no field made_up"),
        ((200, {}, b"[true]"), "the answer has no field made_up"),
        ((200, {}, b" " * 1_000_001), "an answer larger than 1000000 bytes"),
        ((200, {}, b'{"made_up": NaN}'), UNUSABLE.reason),
        ((200, {}, b'{"made_up": "yes"}'), UNUSABLE.reason),
    ],
)
def test_says_why_there_is_no_answer(played: Played, reply: Reply, reason: str) -> None:
    played.reply = lambda _: reply
    assert ask(Address(played.url), "a") == [Failure(reason)]


@pytest.mark.parametrize(
    "field", ["result.1", "result.-1", "result.x", "result.0.0.0", "made_up.x"]
)
def test_a_path_that_leads_nowhere(played: Played, field: str) -> None:
    played.reply = lambda _: (200, {}, b'{"result": [[true]], "made_up": "x"}')
    expected = [Failure(f"the answer has no field {field}")]
    assert ask(Address(played.url, answer_field=field), "a") == expected


def test_follows_no_redirect(played: Played) -> None:
    for status in (301, 302, 303, 307, 308):
        reply: Reply = (status, {"Location": "/other"}, b"")
        played.reply = lambda _, reply=reply: reply  # type: ignore[misc]
        assert ask(Address(played.url), "a") == [Failure(f"HTTP {status}")]
    assert {path for _, path, _, _ in played.requests} == {"/check?v=1"}


def test_the_time_limit_holds_for_the_whole_answer(played: Played) -> None:
    played.drip = True
    played.reply = lambda _: (200, {}, b" " * 100)
    start = time.perf_counter()
    assert ask(Address(played.url), "a", timeout=1) == [Failure("no answer within 1 seconds")]
    assert time.perf_counter() - start < 5


def test_nobody_there(played: Played) -> None:
    url = played.url
    played.shutdown()
    played.server_close()
    assert ask(Address(url), "a", timeout=5) == [Failure("no connection")]


def test_stops_after_too_many_failures_in_a_row(played: Played) -> None:
    played.reply = lambda _: (500, {}, b"")
    answers = ask(Address(played.url), *["a"] * 60)
    assert answers == [Failure("HTTP 500")] * 20 + [NOT_ASKED] * 40
    assert len(played.requests) == 20


@pytest.mark.parametrize(
    ("url", "problem"),
    [
        ("ftp://localhost/a", "The address does not start with http:// or https://"),
        ("file:///etc/passwd", "The address does not start with http:// or https://"),
        ("localhost:80", "The address does not start with http:// or https://"),
        ("http://", "The address names no computer"),
        ("http://[::1/", "The address names no computer"),
        ("http://user:secret@localhost/", "Leave the user name out of the address"),
        ("http://localhost:99999/", "The address has a port that does not exist"),
        ("http://localhost/a b", "The address holds a blank or a control character"),
        ("http://localhost/\r\nX: y", "The address holds a blank or a control character"),
    ],
)
def test_refuses_an_address(url: str, problem: str) -> None:
    with pytest.raises(CheckerError) as error:
        Address(url)
    assert str(error.value) == problem


def test_a_key_never_travels_in_the_open() -> None:
    key = {"Authorization": "secret"}
    for url in ("http://example.com/", "http://localhost.example.com/", "http://127.0.0.2.nip.io/"):
        with pytest.raises(CheckerError, match=r"^A header from a variable needs https$"):
            Address(url, headers=key)
        Address(url)
    for url in (
        "https://example.com/",
        "http://LOCALHOST:1/",
        "http://127.0.0.1/",
        "http://[::1]/",
    ):
        assert "secret" not in repr(Address(url, headers=key))


@pytest.mark.parametrize(
    ("headers", "problem"),
    [
        ({"Host": "secret"}, "The header Host is set by us"),
        ({"content-type": "secret"}, "The header content-type is set by us"),
        ({"CONTENT-LENGTH": "secret"}, "The header CONTENT-LENGTH is set by us"),
        ({"a b": "secret"}, "A header has a name that is not allowed"),
        ({"": "secret"}, "A header has a name that is not allowed"),
        ({"X-Key": "sec\r\nret"}, "The value of the header X-Key is not allowed"),
        ({"X-Key": "\u20ac"}, "The value of the header X-Key is not allowed"),
    ],
)
def test_refuses_a_header(headers: dict[str, str], problem: str) -> None:
    with pytest.raises(CheckerError) as error:
        Address("https://example.com/", headers=headers)
    assert str(error.value) == problem


def test_names_a_certificate_that_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    def connect(_: HTTPSConnection) -> None:
        raise ssl.SSLCertVerificationError("self-signed")

    monkeypatch.setattr(HTTPSConnection, "connect", connect)
    reason = "the certificate is not accepted"
    assert ask(Address("https://localhost:1/"), "a") == [Failure(reason)]

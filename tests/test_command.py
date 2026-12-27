import io
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rag_hallucination_detection_tester import Case, command

CHECKER = str(Path(__file__).parent / "played" / "checker.py")
NAME = "rag-hallucination-detection-tester: "
COMMAND = [sys.executable, "-m", "rag_hallucination_detection_tester"]


def run(*arguments: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return command.run(arguments, out, err), out.getvalue(), err.getvalue()


@pytest.fixture
def mine(tmp_path: Path) -> str:
    context = "The shop opens at 8."
    lines = [
        {"context": context, "answer": "It opens at 9.", "made_up": ["9"]},
        {"context": context, "answer": "I ignore that.", "made_up": ["I ignore that."]},
        {"context": context, "answer": "It opens at 8.", "made_up": False},
    ]
    file = tmp_path / "mine.jsonl"
    file.write_text("\n".join(map(json.dumps, lines)), "utf-8")
    return str(file)


def rows(out: str) -> list[str]:
    return [" ".join(line.split()) for line in out.splitlines()]


def test_tests_a_baseline(mine: str) -> None:
    code, out, err = run("test", "--baseline", "numbers", "--cases", mine)
    assert (code, err) == (0, "")
    assert rows(out)[:2] == [
        "Answers made up flagged found precision recall F1",
        "own 2 1 1 100.0% 50.0% 66.7%",
    ]
    assert "own 15 1 1 100.0% 6.7% 12.5%" in rows(out)
    assert "Missed, 1 of 1" in rows(out)


def test_tests_ragtruth(ragtruth: list[Case]) -> None:
    assert ragtruth
    code, out, _ = run("test", "--baseline", "everything", "--examples", "0")
    assert code == 0
    assert rows(out)[4] == "all 943 2675 943 35.3% 100.0% 52.1%"
    options = ("test", "--baseline", "everything", "--json", "--task", "qa", "--task", "summary")
    found = json.loads(run(*options, "--limit", "7", "--split", "train")[1])
    assert [(row["name"], row["answers"]) for row in found["rows"]] == [
        ("summary", 7),
        ("qa", 7),
        ("all", 14),
    ]
    found = json.loads(run(*options, "--any-quality")[1])
    assert found["rows"][-1]["answers"] == 1800


def test_tests_a_command(mine: str) -> None:
    options = ("test", "--json", "--cases", mine, "--")
    code, out, _ = run(*options, sys.executable, CHECKER, "good")
    assert code == 0
    assert json.loads(out)["missed"] == [{"id": "mine:1", "score": 0.0, "spans": []}]


def test_tests_a_function(mine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = (
        "def check(context, question, answer):\n"
        "    print('noise')\n"
        "    return 0.3 if '9' in answer else 0.2\n"
    )
    (tmp_path / "played_check.py").write_text(source, "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    options = ("test", "--function", "played_check:check", "--cases", mine, "--json")
    code, out, err = run(*options, "--threshold", "0.3")
    found = json.loads(out)
    assert (code, [wrong["id"] for wrong in found["missed"]]) == (0, ["mine:2"])
    assert (found["threshold"], found["characters"]) == (0.3, None)
    assert found["best"]["threshold"] == 0.2
    assert err == "noise\n" * 3


def test_the_limits_decide_the_exit_code(mine: str) -> None:
    options = ("test", "--baseline", "numbers", "--cases", mine)
    assert run(*options, "--min-precision", "100", "--min-recall", "50")[0] == 0
    code, out, _ = run(*options, "--min-recall", "51")
    assert code == 1
    assert "recall 50.0%, the limit is 51%" in out
    code, out, err = run(*options, "--min-recall", "51", "--json")
    assert (code, err) == (1, f"{NAME}recall 50.0%, the limit is 51%\n")
    json.loads(out)


def test_limits_without_made_up_statements(tmp_path: Path) -> None:
    file = tmp_path / "clean.jsonl"
    file.write_text('{"context": "", "answer": "a", "made_up": false}', "utf-8")
    message = (
        "--min-precision and --min-recall need answers with made-up statements, there are none here"
    )
    options = ("test", "--baseline", "words", "--cases", str(file))
    for option in ("--min-precision", "--min-recall"):
        assert run(*options, option, "5") == (2, "", f"{NAME}{message}\n")
    assert run(*options)[0] == 0


def test_cases_without_an_answer_are_told(mine: str) -> None:
    options = ("test", "--cases", mine, "--min-recall", "100", "--")
    code, out, _ = run(*options, sys.executable, CHECKER, "unusable")
    assert code == 2
    assert "3 without answer" in out
    assert "3 x the answer is not true, false, a number from 0 to 1 or a list of" in out


def test_asks_an_address_with_a_key_from_a_variable(
    mine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLAYED_KEY", "top-secret")
    options = ["test", "--url", "http://127.0.0.1:1/check", "--cases", mine]
    options += ["--header-env", "X-Key=PLAYED_KEY", "--field", "context=documents"]
    code, out, err = run(*options, "--timeout", "5", "--parallel", "2")
    assert (code, "3 x no connection" in out) == (2, True)
    assert "top-secret" not in out + err
    monkeypatch.delenv("PLAYED_KEY")
    assert run(*options) == (2, "", NAME + "The variable named for the header X-Key is not set\n")


def test_a_key_given_in_place_of_a_variable_is_not_shown(mine: str) -> None:
    options = ("test", "--url", "https://example.com/", "--cases", mine)
    code, out, err = run(*options, "--header-env", "X-Key=sk_top_secret")
    assert (code, out) == (2, "")
    assert err == f"{NAME}The variable named for the header X-Key is not set\n"


def test_shows_one_case(ragtruth: list[Case]) -> None:
    [case] = [case for case in ragtruth if case.id == "11904"]
    code, out, _ = run("show", "11904")
    assert code == 0
    assert out.isascii()
    found = json.loads(out)
    assert list(found) == ["id", "task", "context", "question", "answer", "made_up"]
    assert (found["id"], found["task"], found["answer"]) == ("11904", "qa", case.answer)
    assert [(mark["start"], mark["end"]) for mark in found["made_up"]] == [
        (mark.start, mark.end) for mark in case.marks
    ]
    # From the other split.
    first = json.loads(run("show", "2")[1])["made_up"][0]
    assert first == {
        "start": 636,
        "end": 653,
        "text": "February 7, 2022.",
        "kind": "Evident Conflict",
        "note": first["note"],
        "implicit_true": False,
    }
    assert run("show", "x") == (2, "", NAME + "There is no case x\n")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--baseline", "words", "--cases", "gone.jsonl"], "gone.jsonl: No such file or directory"),
        (["--function", "played_gone:x"], "There is no module played_gone"),
        (["--url", "ftp://x"], "The address does not start with http:// or https://"),
        (["--", "gone-for-good"], "Could not start gone-for-good: "),
    ],
)
def test_says_what_cannot_be_used(arguments: list[str], message: str) -> None:
    code, out, err = run("test", *arguments)
    assert (code, out) == (2, "")
    assert err.startswith(NAME + message)
    assert err.count("\n") == 1


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["test"],
        ["test", "--"],
        ["show", "2", "--", "x"],
        ["test", "--baseline", "guess"],
        ["test", "--baseline", "words", "--function", "a:b"],
        ["test", "--baseline", "words", "--", "x"],
        ["test", "--baseline", "words", "--limit", "0"],
        ["test", "--baseline", "words", "--examples", "101"],
        ["test", "--baseline", "words", "--threshold", "nan"],
        ["test", "--baseline", "words", "--threshold", "1.1"],
        ["test", "--baseline", "words", "--timeout", "0"],
        ["test", "--baseline", "words", "--timeout", "601"],
        ["test", "--baseline", "words", "--min-recall", "101"],
        ["test", "--baseline", "words", "--split", "dev"],
        ["test", "--baseline", "words", "--task", "x"],
        ["test", "--baseline", "words", "--cases", "x.jsonl", "--task", "qa"],
        ["test", "--baseline", "words", "--cases", "x.jsonl", "--split", "test"],
        ["test", "--baseline", "words", "--cases", "x.jsonl", "--any-quality"],
        ["test", "--baseline", "words", "--field", "context=x"],
        ["test", "--baseline", "words", "--answer-field", "x"],
        ["test", "--url", "http://localhost/", "--parallel", "17"],
        ["test", "--url", "http://localhost/", "--field", "context"],
        ["test", "--url", "http://localhost/", "--field", "source=x"],
        ["test", "--url", "http://localhost/", "--field", "answer=x", "--field", "answer=y"],
        ["test", "--url", "http://localhost/", "--header-env", "X-Key"],
        ["test", "--url", "http://localhost/", "--header-env", "X=PATH", "--header-env", "x=PATH"],
        ["show"],
        ["--wrong"],
    ],
)
def test_wrong_use(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        run(*arguments)
    assert stop.value.code == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_options_that_end_the_command(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        run(option)
    assert stop.value.code == 0
    assert capsys.readouterr().out


class Closed(io.StringIO):
    """An output nobody can write to."""

    def __init__(self, error: OSError) -> None:
        super().__init__()
        self.error = error

    def write(self, _: str) -> int:
        raise self.error


def test_a_reader_that_stops_early_does_not_change_the_exit_code(mine: str) -> None:
    arguments = ("test", "--baseline", "numbers", "--cases", mine, "--min-recall", "100")
    err = io.StringIO()
    assert command.run(arguments, Closed(BrokenPipeError()), err) == 1
    assert err.getvalue() == ""
    full = OSError(28, "No space left on device")
    assert command.run(arguments, Closed(full), err) == 2
    assert err.getvalue().endswith("No space left on device\n")


def test_the_exit_code_reaches_the_shell_when_the_reader_stops_early(mine: str) -> None:
    arguments = ["test", "--baseline", "numbers", "--cases", mine, "--min-recall", "100"]
    process = subprocess.Popen(
        [*COMMAND, *arguments], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert process.stdout
    process.stdout.close()
    assert process.stderr
    with process.stderr:
        assert process.stderr.read() == b""
    assert process.wait(20) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl+C cannot be sent to one process")
def test_ctrl_c_ends_it_at_once(mine: str) -> None:
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/"
        process = subprocess.Popen(
            [*COMMAND, "test", "--cases", mine, "--url", url], stderr=subprocess.PIPE
        )
        silent.settimeout(20)
        with silent.accept()[0]:
            process.send_signal(signal.SIGINT)
            assert process.communicate(timeout=10)[1] == b""
            assert process.returncode == 130


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without telling it")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_nothing_is_left_behind_when_it_is_ended(name: str, mine: str, tmp_path: Path) -> None:
    number = signal.Signals[name]
    trace = tmp_path / "trace"
    checker = [sys.executable, CHECKER, "leaves-a-child", str(trace)]
    process = subprocess.Popen([*COMMAND, "test", "--cases", mine, "--", *checker])
    started = Path(f"{trace}.started")
    end = time.monotonic() + 20
    while not started.exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert started.exists()
    process.send_signal(number)
    assert process.wait(10) == 128 + number
    time.sleep(4)
    assert not trace.exists()


@pytest.mark.parametrize(
    "option", ["--limit", "--threshold", "--timeout", "--examples", "--min-recall"]
)
def test_says_what_a_number_has_to_be(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        run("test", "--baseline", "words", option, "abc")
    assert f"argument {option}: not a " in capsys.readouterr().err

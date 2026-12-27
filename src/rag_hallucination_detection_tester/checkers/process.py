"""A checker that is a command: JSON lines in, JSON lines out."""

import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from queue import Empty, Full, Queue
from time import monotonic
from typing import IO, cast

from rag_hallucination_detection_tester.checkers import MAX_ANSWER, SHORT
from rag_hallucination_detection_tester.core.answers import (
    Answer,
    CheckerError,
    Failure,
    read_answer,
)
from rag_hallucination_detection_tester.core.cases import Case

# What the reader puts in the queue: a line, or None at the end of the output.
Lines = Queue[bytes | None]
JOIN_SECONDS = 5


def ask_command(command: Sequence[str], cases: Sequence[Case], *, timeout: float) -> list[Answer]:
    """Start the command once and give it every case; ``timeout`` is the longest silence."""
    process = _start(command)
    stdin, stdout = cast("IO[bytes]", process.stdin), cast("IO[bytes]", process.stdout)
    # Short, as each line may have a million bytes.
    lines: Lines = Queue(maxsize=16)
    stop = threading.Event()
    writer = threading.Thread(target=_write, args=(stdin, cases), daemon=True)
    reader = threading.Thread(target=_read, args=(stdout, lines, stop), daemon=True)
    try:
        writer.start()
        reader.start()
        answers, problem = _collect(lines, cases, timeout)
        if problem is None:
            problem = _ending(process, timeout)
    finally:
        stop.set()
        _end(process)
        # A process that left the group may hold a pipe open: it is not waited for without end,
        # and a pipe in use is not closed, as that would wait too.
        for thread, pipe in ((writer, stdin), (reader, stdout)):
            if thread.ident is not None:
                thread.join(JOIN_SECONDS)
            if not thread.is_alive():
                _close(pipe)
    return [answers.get(number, Failure(problem)) for number in range(1, len(cases) + 1)]


def _start(command: Sequence[str]) -> subprocess.Popen[bytes]:
    """Start the command without a shell, in a process group of its own."""
    try:
        return subprocess.Popen(  # noqa: S603 - running the command of the user is the purpose
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
    except (OSError, ValueError) as error:
        why = getattr(error, "strerror", None) or type(error).__name__
        raise CheckerError(f"Could not start {command[0]}: {why}") from error


def _write(pipe: IO[bytes], cases: Sequence[Case]) -> None:
    """Send one line for every case and then the end of input."""
    # A command that ends or stops reading breaks the pipe: its answers tell what that means.
    with suppress(OSError, ValueError):
        for number, case in enumerate(cases, 1):
            sent = {
                "id": number,
                "context": case.context,
                "question": case.question,
                "answer": case.answer,
            }
            pipe.write(json.dumps(sent).encode("ascii") + b"\n")
        pipe.close()


def _read(pipe: IO[bytes], lines: Lines, stop: threading.Event) -> None:
    """Hand over line after line, each no longer than the limit."""
    while not stop.is_set():
        line = pipe.readline(MAX_ANSWER + 1)
        _put(lines, line or None, stop)
        if not line or len(line) > MAX_ANSWER:
            return


def _put(lines: Lines, line: bytes | None, stop: threading.Event) -> None:
    """Wait for room in the queue, but not after the end."""
    while not stop.is_set():
        with suppress(Full):
            lines.put(line, timeout=0.05)
            return


def _collect(
    lines: Lines, cases: Sequence[Case], timeout: float
) -> tuple[dict[int, Answer], str | None]:
    """Gather answers until the output ends (None) or something is wrong.

    Only the first answer to a case puts off the time limit.
    """
    answers: dict[int, Answer] = {}
    silence = f"no answer within {timeout:g} seconds"
    deadline = monotonic() + timeout
    while True:
        left = deadline - monotonic()
        if left <= 0:
            return answers, silence
        try:
            line = lines.get(timeout=min(left, SHORT))
        except Empty:
            continue
        if line is None:
            return answers, None
        if len(line) > MAX_ANSWER:
            return answers, f"a line longer than {MAX_ANSWER} bytes"
        number, value = _parse(line, len(cases))
        if number is None:
            continue
        if number in answers:
            answers[number] = Failure("answered twice")
        else:
            answers[number] = read_answer(value, cases[number - 1].answer)
            deadline = monotonic() + timeout


def _parse(line: bytes, total: int) -> tuple[int | None, object]:
    """Read ``{"id": 1, "made_up": true}`` with an id we sent; anything else is ignored."""
    try:
        found = json.loads(line)
    except (ValueError, RecursionError):
        return None, None
    if not isinstance(found, dict) or "made_up" not in found:
        return None, None
    number = found.get("id")
    # True is an int too.
    if type(number) is not int or not 1 <= number <= total:
        return None, None
    return number, found["made_up"]


def _ending(process: subprocess.Popen[bytes], timeout: float) -> str:
    """Say how the command ended, after its output did."""
    try:
        code = process.wait(timeout)
    except subprocess.TimeoutExpired:
        return f"no answer within {timeout:g} seconds"
    return f"the command ended with exit code {code}"


def _end(process: subprocess.Popen[bytes]) -> None:
    """End the command and every process it started."""
    if sys.platform == "win32":
        # The full path, so that no other program of that name is run.
        taskkill = Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"
        subprocess.run(  # noqa: S603 - fixed command, the number is ours
            [taskkill, "/T", "/F", "/PID", str(process.pid)],
            check=False,
            capture_output=True,
        )
    else:
        # The group may be gone already.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    # A command that runs as another user, such as one with sudo, cannot be ended by us.
    with suppress(subprocess.TimeoutExpired):
        process.wait(JOIN_SECONDS)


def _close(pipe: IO[bytes]) -> None:
    with suppress(OSError):
        pipe.close()

"""A checker that is a command: JSON lines in, JSON lines out."""

import subprocess
from collections.abc import Sequence
from queue import Queue

from rag_hallucination_detection_tester.core.answers import Answer
from rag_hallucination_detection_tester.core.cases import Case

# What the reader hands over: a line, or None at the end of the output.
Lines = Queue[bytes | None]
JOIN_SECONDS = 5


def ask_command(command: Sequence[str], cases: Sequence[Case], *, timeout: float) -> list[Answer]:
    """Start the command once and give it every case; ``timeout`` is the longest silence."""
    raise NotImplementedError


def _start(command: Sequence[str]) -> subprocess.Popen[bytes]:
    """Start the command without a shell, in a process group of its own."""
    raise NotImplementedError


def _collect(
    lines: Lines, cases: Sequence[Case], timeout: float
) -> tuple[dict[int, Answer], str | None]:
    """Gather answers until the output ends (None) or something is wrong."""
    raise NotImplementedError

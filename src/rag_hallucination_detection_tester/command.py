"""The command."""

from collections.abc import Sequence
from typing import TextIO


def run(arguments: Sequence[str], stdout: TextIO, stderr: TextIO) -> int:
    """Run the command and return its exit code. Wrong arguments leave through ``SystemExit``."""
    raise NotImplementedError

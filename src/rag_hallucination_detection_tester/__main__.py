"""Joins the command to the process."""

import io
import os
import sys

from rag_hallucination_detection_tester.command import run

INTERRUPTED = 130  # what a shell gives for Ctrl+C


def main() -> None:
    """Run the command with the arguments of this process."""
    # A console that cannot show a character gets its code, not an error.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        code = run(sys.argv[1:], sys.stdout, sys.stderr)
    except KeyboardInterrupt:
        # The usual exit would wait for the requests that are on their way.
        os._exit(INTERRUPTED)
    try:
        sys.stdout.flush()
    except OSError:
        # run() has dealt with it. What could not be written is not tried again at the exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    sys.exit(code)


if __name__ == "__main__":
    main()

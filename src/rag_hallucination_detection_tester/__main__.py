"""Joins the command to the process."""

import io
import os
import signal
import sys

from rag_hallucination_detection_tester.command import run


class Ended(KeyboardInterrupt):
    """Somebody wants us to end. Like Ctrl+C it goes through everything a checker does."""


def _end(number: int, _: object) -> None:
    raise Ended(number)


def main() -> None:
    """Run the command with the arguments of this process."""
    # A console that cannot show a character gets its code, not an error.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    # Without this a command we test would go on after us. Windows has no SIGHUP, and who started
    # us with nohup wants it ignored.
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number and signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, _end)
    try:
        code = run(sys.argv[1:], sys.stdout, sys.stderr)
    except KeyboardInterrupt as end:
        # What a shell gives for a signal. The usual exit would wait for the requests that are on
        # their way.
        os._exit(128 + (end.args[0] if isinstance(end, Ended) else signal.SIGINT))
    try:
        sys.stdout.flush()
    except OSError:
        # run() has dealt with it. What could not be written is not tried again at the exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    sys.exit(code)


if __name__ == "__main__":
    main()

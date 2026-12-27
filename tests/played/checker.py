"""Checkers that are played for the tests: ``python checker.py <behavior>``."""

import json
import subprocess
import sys
import time
from pathlib import Path


def asked() -> list[tuple[int, str]]:
    return [(line["id"], line["answer"]) for line in map(json.loads, sys.stdin)]


def answer(number: object, made_up: object) -> None:
    print(json.dumps({"id": number, "made_up": made_up}), flush=True)


def main(behavior: str) -> int:  # noqa: C901, PLR0912
    if behavior == "good":
        for number, text in asked():
            answer(number, ["ignore"] if "ignore" in text else [])
    elif behavior == "line-by-line":
        for line in sys.stdin:
            print("x" * 1000)
            answer(json.loads(line)["id"], 0.5)
    elif behavior == "backwards-and-noisy":
        for number, text in reversed(asked()):
            print(f"loading {{ {text}\n[1]\n{'[' * 100_000}")
            answer(True, True)
            answer(str(number), True)
            answer(0, True)
            answer(-number, True)
            answer(10**9, True)
            print(json.dumps({"id": number}))
            answer(number, text == "a")
    elif behavior == "twice":
        for number, _ in asked():
            answer(number, False)
            answer(1, False)
    elif behavior == "unusable":
        for number, _ in asked():
            answer(number, "true")
    elif behavior == "dies":
        number, _ = asked()[0]
        answer(number, True)
        return 3
    elif behavior == "reads-nothing":
        return 0
    elif behavior == "long-line":
        answer(1, True)
        while True:
            sys.stdout.write("x" * 100_000)
    elif behavior == "not-utf-8":
        sys.stdout.buffer.write(b"\xff\n")
        for number, _ in asked():
            answer(number, True)
    elif behavior == "keeps":
        line = sys.stdin.readline()
        Path(sys.argv[2]).write_text(line, "ascii")
        answer(1, [])
    elif behavior == "silent":
        time.sleep(30)
    elif behavior == "leaves-a-child":
        code = f"import time, pathlib; time.sleep(3); pathlib.Path({sys.argv[2]!r}).write_text('x')"
        subprocess.Popen([sys.executable, "-c", code])
        Path(sys.argv[2] + ".started").write_text("x", "utf-8")
        time.sleep(30)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

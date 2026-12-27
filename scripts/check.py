"""Runs the checks and prints only what fails: ``python scripts/check.py [name ...]``."""

import subprocess
import sys
import time

PYTHON = [sys.executable, "-m"]
CHECKS = {
    "lint": [[*PYTHON, "ruff", "check", "."], [*PYTHON, "ruff", "format", "--check", "."]],
    "types": [[*PYTHON, "mypy"]],
    "tests": [[*PYTHON, "coverage", "run", "-m", "pytest"], [*PYTHON, "coverage", "report"]],
    "package": [[sys.executable, "scripts/package.py"]],
    "audit": [
        [*PYTHON, "pip_audit", "--require-hashes", "--disable-pip", "-r", "requirements-dev.txt"]
    ],
    "mutation": [[sys.executable, "scripts/mutation.py"]],
}


def main(names: list[str]) -> int:
    """Run the named checks, or all of them."""
    unknown = set(names) - set(CHECKS)
    if unknown:
        print(f"No such check: {', '.join(sorted(unknown))}. There are: {', '.join(CHECKS)}")
        return 2
    failed = False
    for name in names or CHECKS:
        start = time.perf_counter()
        for command in CHECKS[name]:
            result = subprocess.run(command, check=False, capture_output=True, text=True)
            if result.returncode:
                failed = True
                print(f"{name}: FAILED\n{result.stdout}{result.stderr}")
                break
        else:
            print(f"{name}: ok ({time.perf_counter() - start:.0f} s)")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

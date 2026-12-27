"""Changes the core on purpose; every change has to break a test. Not on Windows."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Run mutmut afresh and fail when a change survived."""
    shutil.rmtree("mutants", ignore_errors=True)
    mutmut = [sys.executable, "-m", "mutmut"]
    run = subprocess.run([*mutmut, "run"], check=False, capture_output=True, text=True)
    subprocess.run([*mutmut, "export-cicd-stats"], check=False, stdout=subprocess.DEVNULL)
    stats = Path("mutants/mutmut-cicd-stats.json")
    if run.returncode or not stats.exists():
        print(run.stdout[-3000:], run.stderr[-3000:])
        return 1
    counts = json.loads(stats.read_text("utf-8"))
    # A change that makes the tests hang is noticed too.
    noticed = counts["killed"] + counts["timeout"]
    print(f"{noticed} of {counts['total']} changes broke a test", flush=True)
    if 0 < counts["total"] == noticed:
        return 0
    subprocess.run([*mutmut, "results"], check=False)
    print("See one with: python -m mutmut show <name>")
    return 1


if __name__ == "__main__":
    sys.exit(main())

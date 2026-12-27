"""Builds the package, checks its size, installs it in an empty environment and uses it."""

import json
import subprocess
import sys
import tempfile
import tomllib
import venv
from pathlib import Path

NAME = "rag-hallucination-detection-tester"
MODULE = NAME.replace("-", "_")


def main() -> None:
    """Build, measure, install and use; the first failure stops with an error."""
    project = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]
    budget = json.loads(Path("size-budget.json").read_text("utf-8"))
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        # Without --wheel the wheel is built from the source archive, so that is tested too.
        build = [sys.executable, "-m", "build", "--no-isolation", "--outdir", name]
        subprocess.run(build, check=True, stdout=subprocess.DEVNULL)
        [wheel] = folder.glob("*.whl")
        [archive] = folder.glob("*.tar.gz")
        sizes = {
            "wheel": wheel.stat().st_size,
            "archive": archive.stat().st_size,
            "dependencies": len(project["dependencies"]),
        }
        for what, size in sizes.items():
            print(f"{what}: {size} of {budget[what]}")
        if any(size > budget[what] for what, size in sizes.items()):
            sys.exit("Larger than size-budget.json allows.")

        venv.create(folder / "env", with_pip=True)
        scripts = folder / "env" / ("Scripts" if sys.platform == "win32" else "bin")
        pip = [str(scripts / "python"), "-m", "pip", "--disable-pip-version-check", "install", "-q"]
        subprocess.run([*pip, wheel], check=True)

        own = folder / "own.jsonl"
        case = {"context": "Open at 8.", "answer": "Open at 9.", "made_up": ["9"]}
        own.write_text(json.dumps(case), "utf-8")
        use = (
            f"from {MODULE} import evaluate, load_file\n"
            "cases = load_file('own.jsonl')\n"
            "assert evaluate(lambda c, q, a: ['9'], cases).rows[0].characters.f1 == 1\n"
            "assert evaluate(lambda c, q, a: 0.2, cases).missed[0].id == 'own:1'\n"
        )
        subprocess.run([scripts / "python", "-c", use], check=True, cwd=folder)
        test: list[str | Path] = [
            scripts / NAME,
            "test",
            "--baseline",
            "numbers",
            "--cases",
            own,
            "--min-recall",
        ]
        found = subprocess.run([*test, "100", "--json"], check=True, capture_output=True)
        if json.loads(found.stdout)["rows"][0]["recall"] != 1:
            sys.exit(f"The command gave {found.stdout!r}")
        version = subprocess.run(
            [scripts / "python", "-m", MODULE, "--version"], check=True, capture_output=True
        )
        if version.stdout.decode().strip() != project["version"]:
            sys.exit(f"--version gave {version.stdout!r}")
    print("library and command work")


if __name__ == "__main__":
    main()

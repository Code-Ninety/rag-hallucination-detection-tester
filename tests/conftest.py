"""Loaded before the tests."""

# Looking up a computer loads this. When two threads do it while coverage measures, coverage
# removes it again halfway (coverage.misc.sys_modules_saved) and the test fails now and then.
import encodings.idna  # noqa: F401
import os
import signal
from pathlib import Path

import pytest
from hypothesis import settings

from rag_hallucination_detection_tester import Case, load_cases

HERE = Path(__file__).resolve().parent.parent
# The mutation tests run in a copy of the project, in the folder "mutants".
PROJECT = HERE.parent if HERE.name == "mutants" else HERE
# A shell that starts the tests in the background ignores Ctrl+C, and so would every process
# started here. The tests of Ctrl+C need the usual behaviour.
signal.signal(signal.SIGINT, signal.default_int_handler)

# A busy computer is no fault of the code. Tests of speed measure the time themselves.
settings.register_profile("no-deadline", deadline=None)
settings.load_profile("no-deadline")

os.environ.setdefault("RAGTRUTH_DIR", str(PROJECT / ".ragtruth"))


@pytest.fixture(scope="session")
def ragtruth() -> list[Case]:
    """RAGTruth itself, fetched once if it is not there."""
    return load_cases()

"""Loaded before the tests."""

# Looking up a computer loads this. When two threads do it while coverage measures, coverage
# removes it again halfway (coverage.misc.sys_modules_saved) and the test fails now and then.
import encodings.idna  # noqa: F401
import os
from pathlib import Path

import pytest

from rag_hallucination_detection_tester import Case, load_cases

HERE = Path(__file__).resolve().parent.parent
# The mutation tests run in a copy of the project, in the folder "mutants".
PROJECT = HERE.parent if HERE.name == "mutants" else HERE
os.environ.setdefault("RAGTRUTH_DIR", str(PROJECT / ".ragtruth"))


@pytest.fixture(scope="session")
def ragtruth() -> list[Case]:
    """RAGTruth itself, fetched once if it is not there."""
    return load_cases()

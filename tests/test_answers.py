from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester import Failure, Verdict
from rag_hallucination_detection_tester.core.answers import (
    OUTSIDE,
    TOO_MANY,
    UNUSABLE,
    read_answer,
)

TEXT = "Open on Monday, 9 to 5."


class Scalar:
    """Looks like a value of numpy or torch."""

    def __init__(self, value: object) -> None:
        self.value = value

    def item(self) -> object:
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, Verdict(1.0)),
        (False, Verdict(0.0, ())),
        (0, Verdict(0.0)),
        (1, Verdict(1.0)),
        (0.25, Verdict(0.25)),
        (Scalar(0.5), Verdict(0.5)),
        (Scalar(True), Verdict(1.0)),
        ([], Verdict(0.0, ())),
        ((), Verdict(0.0, ())),
        (["Monday"], Verdict(1.0, ((8, 14),))),
        (["Monday", "monday, 9"], Verdict(1.0, ((8, 17),))),
        ([{"start": 0, "end": 4, "confidence": 0.9}, "to"], Verdict(1.0, ((0, 4), (18, 20)))),
        ([{"start": 0, "end": len(TEXT)}], Verdict(1.0, ((0, len(TEXT)),))),
        ([{"start": Scalar(0), "end": Scalar(4)}], Verdict(1.0, ((0, 4),))),
        (["Sunday", "Monday", ""], Verdict(1.0, ((8, 14),), 2)),
        ([" "], Verdict(1.0, (), 1)),
    ],
)
def test_reads_an_answer(value: object, expected: Verdict) -> None:
    assert read_answer(value, TEXT) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        "true",
        "Monday",
        "[]",
        b"x",
        {},
        {"start": 0, "end": 4},
        float("nan"),
        float("inf"),
        -0.001,
        1.001,
        10**400,
        Scalar("yes"),
        Scalar([True]),
        Scalar(ValueError("secret")),
        [None],
        [True],
        [["Monday"]],
        [{}],
        [{"start": 0}],
        [{"start": "0", "end": "4"}],
        [{"start": 0.0, "end": 4.0}],
        [{"start": False, "end": True}],
        ["Monday", 5],
    ],
)
def test_everything_else_is_no_answer(value: object) -> None:
    assert read_answer(value, TEXT) == UNUSABLE


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (3, 3), (4, 3), (0, 24), (10**30, 10**31)])
def test_a_position_outside_the_answer(start: int, end: int) -> None:
    assert read_answer(["Monday", {"start": start, "end": end}], TEXT) == OUTSIDE


def test_a_list_has_a_limit() -> None:
    assert read_answer(["Monday"] * 1000, TEXT) == Verdict(1.0, ((8, 14),))
    assert read_answer(["Monday"] * 1001, TEXT) == TOO_MANY


def test_a_failure_stays_one() -> None:
    assert read_answer(Failure("HTTP 503"), TEXT) == Failure("HTTP 503")


JSON: st.SearchStrategy[Any] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda inner: (
        st.lists(inner, max_size=4)
        | st.dictionaries(st.sampled_from(["start", "end", "x"]), inner, max_size=3)
    ),
    max_leaves=8,
)


@given(JSON, st.text(max_size=20))
def test_whatever_a_checker_says_is_a_verdict_or_a_failure(value: object, text: str) -> None:
    answer = read_answer(value, text)
    if isinstance(answer, Verdict):
        assert 0 <= answer.score <= 1
        assert all(0 <= start < end <= len(text) for start, end in answer.spans or ())
    else:
        assert answer in (UNUSABLE, OUTSIDE)

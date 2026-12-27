import time
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester.core.baselines import (
    BASELINES,
    everything,
    numbers,
    words,
)


def pieces(name: str, context: str, question: str, answer: str) -> list[str]:
    found = BASELINES[name](context, question, answer)
    return [answer[place["start"] : place["end"]] for place in found]


def test_everything() -> None:
    assert everything("c", "q", "abc") == [{"start": 0, "end": 3}]


def test_numbers() -> None:
    context = "Open 9:30-17:00, 1,200 seats, version 1.2."
    answer = "Opens 9:30, 17:00 or 18:00; 1200 seats in 2, 1.2 and 1.20, room B7."
    assert pieces("numbers", context, "What about 7?", answer) == ["18:00", "2", "1.20"]
    assert numbers("", "", "a 5") == [{"start": 2, "end": 3}]


@pytest.mark.parametrize(
    ("answer", "marked"),
    [
        ("The shop opens. It sells green tea!", ["It sells green tea!"]),
        ("the shop SELLS tea", ["the shop SELLS tea"]),
        ("the shop opens tea", []),
        ("Shop\n\n  New tea \nshop", ["New tea"]),
        ("At 9.30 the shop opens at 9.", ["At 9.30 the shop opens at 9."]),
        ("Tea?! Shop. ... Tea.", ["Tea?!", "Tea."]),
        ("  tea  ", ["tea"]),
        ("--- ***", []),
        ("tea_shop", ["tea_shop"]),
    ],
)
def test_words(answer: str, marked: list[str]) -> None:
    assert pieces("words", "The shop", "opens?", answer) == marked


def test_words_gives_places() -> None:
    assert words("a", "", "a. b") == [{"start": 3, "end": 4}]


@given(st.text(), st.text(), st.text(alphabet="ab1,.:!? \n\u00e9", min_size=1))
def test_places_are_inside_the_answer_and_in_order(
    context: str, question: str, answer: str
) -> None:
    for check in BASELINES.values():
        places = [(p["start"], p["end"]) for p in check(context, question, answer)]
        assert all(0 <= start < end <= len(answer) for start, end in places)
        assert places == sorted(places)
        assert all(a[1] <= b[0] for a, b in pairwise(places))


@pytest.mark.parametrize("piece", ["9", "9.", ".", "a", " ", ". ", "9,", "\n"])
def test_long_answers_take_no_long_time(piece: str) -> None:
    text = piece * (1_000_000 // len(piece))
    start = time.perf_counter()
    for check in BASELINES.values():
        check(text, "", text)
        check("", "", text)
    assert time.perf_counter() - start < 30

import json
import time
from hashlib import sha256
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester import Case, Mark
from rag_hallucination_detection_tester.core import cases as module
from rag_hallucination_detection_tester.core.cases import parse_cases, sample, turn

GOOD: dict[str, Any] = {"context": "c", "answer": "It opens at 9.", "made_up": False}


def parse(*lines: object) -> list[Case]:
    text = "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines)
    return parse_cases(text.encode(), "mine")


def test_reads_lines() -> None:
    assert parse(
        GOOD,
        "",
        {**GOOD, "question": "q", "task": "shop-1", "made_up": True, "more": 1},
        {**GOOD, "made_up": ["at 9", {"start": 0, "end": 2}]},
        {**GOOD, "made_up": []},
    ) == [
        Case("mine:1", "own", "c", "", "It opens at 9.", made_up=False),
        Case("mine:3", "shop-1", "c", "q", "It opens at 9.", made_up=True),
        Case("mine:4", "own", "c", "", "It opens at 9.", True, (Mark(9, 13), Mark(0, 2))),
        Case("mine:5", "own", "c", "", "It opens at 9.", made_up=False),
    ]


def test_a_byte_order_mark_and_windows_line_ends_are_fine() -> None:
    line = json.dumps(GOOD).encode()
    content = b"\xef\xbb\xbf" + line + b"\r\n" + line + b"\r\n"
    assert [case.id for case in parse_cases(content, "mine")] == ["mine:1", "mine:2"]


def test_only_a_line_feed_ends_a_line() -> None:
    line = json.dumps({**GOOD, "context": "a\u2028b\x85c"}, ensure_ascii=False)
    assert parse(line)[0].context == "a\u2028b\x85c"


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("{", "this is not JSON"),
        ("[" * 200_000, "this is not JSON"),
        ("[]", "this is not a JSON object"),
        ({"answer": "a", "made_up": True}, '"context" is not a text'),
        ({**GOOD, "answer": None}, '"answer" is not a text'),
        ({**GOOD, "answer": ""}, '"answer" is empty'),
        ({**GOOD, "question": 5}, '"question" is not a text'),
        ({**GOOD, "context": "x" * 1_000_001}, '"context" is longer than 1000000 characters'),
        ({**GOOD, "made_up": "yes"}, '"made_up" is not true, false or a list'),
        ({**GOOD, "made_up": 1}, '"made_up" is not true, false or a list'),
        ({"context": "c", "answer": "a"}, '"made_up" is not true, false or a list'),
        ({**GOOD, "made_up": [5]}, '"made_up" is not true, false or a list'),
        ({**GOOD, "made_up": ["Sunday"]}, 'a quote in "made_up" is not in the answer'),
        (
            {**GOOD, "made_up": [{"start": 0, "end": 99}]},
            '"made_up": a position is empty or outside the answer',
        ),
        (
            {**GOOD, "made_up": ["at"] * 1001},
            '"made_up": more than 1000 quotes and positions',
        ),
        ({**GOOD, "task": "all"}, '"task" is not a name we can use'),
        ({**GOOD, "task": "a b"}, '"task" is not a name we can use'),
        ({**GOOD, "task": "a\n"}, '"task" is not a name we can use'),
        ({**GOOD, "task": "x" * 41}, '"task" is not a name we can use'),
    ],
)
def test_names_the_line_that_is_wrong(line: object, problem: str) -> None:
    with pytest.raises(ValueError) as error:  # noqa: PT011 - the whole message is compared
        parse(GOOD, line)
    assert str(error.value) == f"line 2: {problem}"


def test_other_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match=r"^line 1: this is not UTF-8 text$"):
        parse_cases(b"\xff", "mine")
    with pytest.raises(ValueError, match=r"^there are no cases$"):
        parse_cases(b"\n \n", "mine")
    monkeypatch.setattr(module, "MAX_CASES", 2)
    assert len(parse(GOOD, GOOD)) == 2
    with pytest.raises(ValueError, match=r"^there are more than 2 cases$"):
        parse(GOOD, GOOD, GOOD)


@given(st.binary(max_size=60))
def test_any_bytes_give_cases_or_a_message(content: bytes) -> None:
    try:
        assert parse_cases(content, "mine")
    except ValueError as error:
        assert type(error) is ValueError  # noqa: PT017 - not UnicodeDecodeError and the like


def test_a_long_file_takes_no_long_time() -> None:
    start = time.perf_counter()
    assert len(parse(*[json.dumps(GOOD)] * 100_000)) == 100_000
    assert time.perf_counter() - start < 10


def test_a_sample_is_part_of_a_larger_one() -> None:
    cases = [Case(f"{n}", "ab"[n % 2], "", "", "x", made_up=False) for n in range(40)]
    small, large = sample(cases, 3), sample(cases, 5)
    assert [case.task for case in small].count("a") == 3
    assert (len(small), len(large), sample(cases, 99)) == (6, 10, cases)
    assert set(small) < set(large)
    assert large == [case for case in cases if case in large]
    first = min(range(0, 40, 2), key=lambda n: sha256(str(n).encode()).hexdigest())
    assert sample(cases, 1)[0] == cases[first] or sample(cases, 1)[1] == cases[first]
    assert turn("24") == sha256(b"24").digest()

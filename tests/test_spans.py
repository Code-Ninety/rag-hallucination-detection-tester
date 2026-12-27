import time
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester.core.spans import Quotes, length, merge, overlap

SPANS = st.lists(
    st.tuples(st.integers(0, 40), st.integers(1, 9)).map(lambda pair: (pair[0], sum(pair)))
)


def characters(spans: object) -> set[int]:
    assert isinstance(spans, list | tuple)
    return {place for start, end in spans for place in range(start, end)}


def test_joins_spans_that_overlap_or_touch() -> None:
    assert merge([(5, 7), (0, 2), (1, 3), (3, 4), (5, 6)]) == ((0, 4), (5, 7))
    assert merge([]) == ()
    assert merge([(0, 9), (1, 2)]) == ((0, 9),)


@given(SPANS, SPANS)
def test_counts_like_sets_of_characters(first: list[tuple[int, int]], second: object) -> None:
    assert isinstance(second, list)
    one, two = merge(first), merge(second)
    assert characters(one) == characters(first)
    assert all(a[1] < b[0] for a, b in pairwise(one))
    assert length(one) == len(characters(first))
    assert overlap(one, two) == len(characters(first) & characters(second))


@pytest.mark.parametrize(
    ("text", "quote", "place"),
    [
        ("ab ab", "ab", (0, 2)),
        ("The the", "the", (4, 7)),
        ("one Two\n  three", "two three", (4, 15)),
        ("one two", " ONE\ttwo ", (0, 7)),
        ("a  b", "a b", (0, 4)),
        ("x \u00e9T\u00c9 y", "\u00c9t\u00e9", (2, 5)),
        ("Stra\u00dfe 5", "strasse", (0, 6)),
        ("\N{GRINNING FACE} Yes.", "yes", (2, 5)),
        ("yes  no", "yes no?", None),
        ("abc", "", None),
        ("a b", " ", None),
        ("", "a", None),
        ("a.c", "abc", None),
    ],
)
def test_finds_a_quote(text: str, quote: str, place: tuple[int, int] | None) -> None:
    assert Quotes(text).find(quote) == place


@given(st.text(max_size=30), st.data())
def test_finds_every_piece_of_the_text(text: str, data: st.DataObject) -> None:
    start = data.draw(st.integers(0, len(text)))
    end = data.draw(st.integers(start, len(text)))
    quote = text[start:end]
    found = Quotes(text).find(quote)
    if not quote.strip():
        assert found is None
    else:
        assert found == (text.find(quote), text.find(quote) + len(quote))


@given(st.text(max_size=30), st.text(max_size=10))
def test_a_place_is_always_inside_the_text(text: str, quote: str) -> None:
    found = Quotes(text).find(quote)
    assert found is None or 0 <= found[0] < found[1] <= len(text)


def test_long_texts_take_no_long_time() -> None:
    start = time.perf_counter()
    quotes = Quotes("a " * 500_000)
    assert quotes.find("A " * 250_000 + "b") is None
    assert quotes.find("A\n" * 250_000) == (0, 499_999)
    many = [(place, place + 3) for place in range(0, 2_000_000, 4)]
    assert overlap(merge(many), merge(many)) == length(merge(many)) == 1_500_000
    assert time.perf_counter() - start < 30

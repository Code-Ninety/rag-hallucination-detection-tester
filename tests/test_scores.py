import time
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester import Answer, Case, Failure, Kind, Mark, Rates, Verdict
from rag_hallucination_detection_tester.core.cases import turn
from rag_hallucination_detection_tester.core.scores import (
    Best,
    Wrong,
    check_threshold,
    limits_missed,
    score,
)

EVIDENT = Mark(0, 4, "Evident Conflict")
SUBTLE = Mark(2, 6, "Subtle Conflict")
NO = Verdict(0.0, ())


def case(name: str, *marks: Mark, task: str = "qa", made_up: bool = False) -> Case:
    return Case(name, task, "c", "q", "0123456789", made_up or bool(marks), marks)


def test_rates() -> None:
    rates = Rates(made_up=4, flagged=5, found=2)
    assert (rates.precision, rates.recall) == (0.4, 0.5)
    assert rates.f1 == pytest.approx(4 / 9)
    nothing = Rates(4, 0, 0)
    assert (nothing.precision, nothing.recall, nothing.f1) == (None, 0.0, 0.0)
    clean = Rates(0, 0, 0)
    assert (clean.precision, clean.recall, clean.f1) == (None, None, None)


def test_counts_answers_characters_and_kinds() -> None:
    cases = [
        case("1", EVIDENT, SUBTLE, task="b"),
        case("2", EVIDENT, EVIDENT, task="b"),
        case("3", task="b"),
        case("4", task="a"),
        case("5", SUBTLE, task="a"),
    ]
    answers: list[Answer] = [
        Verdict(1.0, ((3, 5), (8, 9))),
        NO,
        Verdict(1.0, ((0, 10),), 2),
        NO,
        Failure("HTTP 503"),
    ]
    report = score(cases, answers, 0.5)
    assert [(row.name, row.answers, row.unanswered) for row in report.rows] == [
        ("b", 3, 0),
        ("a", 2, 1),
        ("all", 5, 1),
    ]
    assert [row.rates for row in report.rows] == [Rates(2, 2, 1), Rates(0, 0, 0), Rates(2, 2, 1)]
    assert [row.characters for row in report.rows] == [
        Rates(10, 13, 2),
        Rates(0, 0, 0),
        Rates(10, 13, 2),
    ]
    assert report.kinds == (Kind("Evident Conflict", 2, 1), Kind("Subtle Conflict", 1, 1))
    assert report.missed == (Wrong("2", 0.0, ()),)
    assert report.false_alarms == (Wrong("3", 1.0, ((0, 10),)),)
    assert report.unanswered == (("5", "HTTP 503"),)
    assert (report.quotes_not_found, report.best, report.threshold) == (2, None, 0.5)


def test_one_task_has_one_row() -> None:
    assert [row.name for row in score([case("1")], [NO], 0.5).rows] == ["qa"]


@pytest.mark.parametrize("answer", [Verdict(1.0), Verdict(0.2)])
def test_no_characters_without_places(answer: Verdict) -> None:
    report = score([case("1", EVIDENT), case("2")], [NO, answer], 0.5)
    assert all(row.characters is None for row in report.rows)


def test_no_characters_when_people_gave_no_places() -> None:
    whole = Verdict(1.0, ((0, 1),))
    assert score([case("1", made_up=True)], [whole], 0.5).rows[0].characters is None


def test_an_open_case_does_not_hide_the_characters() -> None:
    cases = [case("1", made_up=True), case("2", EVIDENT)]
    report = score(cases, [Failure("x"), Verdict(1.0, ((0, 2),))], 0.5)
    assert report.rows[0].characters == Rates(4, 2, 2)


def test_the_kinds_stand_in_the_order_of_the_authors() -> None:
    kinds = (
        "Evident Conflict",
        "Subtle Conflict",
        "Evident Baseless Info",
        "Subtle Baseless Info",
    )
    marks = [Mark(0, 1, kind) for kind in reversed(kinds)]
    report = score([case("1", *marks), case("2", Mark(0, 1))], [NO, NO], 0.5)
    assert tuple(kind.name for kind in report.kinds) == kinds


def test_the_threshold_itself_counts_as_true() -> None:
    cases = [case(str(n), EVIDENT) for n in range(3)]
    answers = [Verdict(0.29), Verdict(0.3), Verdict(0.31)]
    assert score(cases, answers, 0.3).rows[0].rates == Rates(3, 2, 2)
    assert [wrong.score for wrong in score(cases, answers, 0.3).missed] == [0.29]


def test_the_wrong_ones_are_sorted_by_turn() -> None:
    cases = [case(str(n), *([EVIDENT] if n % 2 else [])) for n in range(20)]
    answers: list[Answer] = [Verdict(0.0 if n % 2 else 1.0) for n in range(18)]
    report = score(cases, [*answers, Failure("a"), Failure("b")], 0.5)
    for ids in (
        [wrong.id for wrong in report.missed],
        [wrong.id for wrong in report.false_alarms],
        [name for name, _ in report.unanswered],
    ):
        assert ids
        assert ids == sorted(ids, key=turn)


def test_the_best_threshold() -> None:
    cases = [case("1", EVIDENT), case("2", EVIDENT), case("3"), case("4")]
    scores = [Verdict(0.9), Verdict(0.4), Verdict(0.3), Verdict(0.1)]
    assert score(cases, scores, 0.5).best == Best(0.4, Rates(2, 2, 2))
    # 0.9 finds one of two with no false alarm, 0.1 both with one in two: the same F1.
    tie = [Verdict(0.9), Verdict(0.1), Verdict(0.1), Verdict(0.1)]
    assert score(cases, tie, 0.5).best == Best(0.9, Rates(2, 1, 1))


def test_no_best_threshold_without_scores_or_with_open_cases() -> None:
    cases = [case("1", EVIDENT), case("2")]
    assert score(cases, [Verdict(1.0), Verdict(0.0)], 0.5).best is None
    assert score(cases, [Verdict(0.7), Failure("x")], 0.5).best is None
    assert score([case("1")], [Verdict(0.7)], 0.5).best is None


SCORES = st.lists(st.tuples(st.booleans(), st.sampled_from([0.0, 0.2, 0.5, 0.7, 1.0])), min_size=1)


@given(SCORES)
def test_no_threshold_is_better_than_the_best(pairs: list[tuple[bool, float]]) -> None:
    cases = [case(str(n), *([EVIDENT] if yes else [])) for n, (yes, _) in enumerate(pairs)]
    answers = [Verdict(value) for _, value in pairs]
    best = score(cases, answers, 0.5).best
    if best is None:
        assert not any(yes for yes, _ in pairs) or {value for _, value in pairs} <= {0.0, 1.0}
        return
    at_best = score(cases, answers, best.threshold).rows[0].rates
    assert at_best == best.rates
    for threshold in (0.2, 0.5, 0.7, 1.0, 0.0):
        other = score(cases, answers, threshold).rows[0].rates
        assert (other.f1 or 0) <= (best.rates.f1 or 0)


def test_a_threshold_outside_the_range() -> None:
    for threshold in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=r"^The threshold is not from 0 to 1\.$"):
            check_threshold(threshold)
    check_threshold(0)
    check_threshold(1)


def test_limits() -> None:
    def missed(answers: list[Any], **limits: float) -> tuple[str, ...]:
        cases = [case("1", EVIDENT), case("2", EVIDENT, task="b"), case("3")]
        return limits_missed(score(cases, answers, 0.5), **limits)

    half = [Verdict(1.0), NO, Verdict(1.0)]
    assert missed(half, precision=50, recall=50) == ()
    assert missed(half) == ()
    assert missed(half, precision=50.1, recall=60) == (
        "precision 50.0%, the limit is 50.1%",
        "recall 50.0%, the limit is 60%",
    )
    assert missed([NO, NO, NO], precision=1) == ("precision -, the limit is 1%",)
    assert missed([NO, NO, NO], recall=0) == ()


def test_a_rate_that_is_the_limit_is_not_below_it() -> None:
    # 64.4 * 250 is a little more than 16100 in binary fractions.
    cases = [case(str(n), EVIDENT) for n in range(250)]
    report = score(cases, [Verdict(1.0) if n < 161 else NO for n in range(250)], 0.5)
    assert limits_missed(report, recall=64.4) == ()
    assert limits_missed(report, recall=64.5) == ("recall 64.4%, the limit is 64.5%",)


def test_many_tasks_take_no_longer_than_one() -> None:
    cases = [case(str(n), task=f"t{n}") for n in range(20_000)]
    start = time.perf_counter()
    report = score(cases, [NO] * len(cases), 0.5)
    assert time.perf_counter() - start < 30
    assert [row.answers for row in report.rows] == [1] * 20_000 + [20_000]


def test_no_characters_when_nothing_was_answered() -> None:
    assert score([case("1", EVIDENT)], [Failure("x")], 0.5).rows[0].characters is None

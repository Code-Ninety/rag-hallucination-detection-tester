from collections.abc import Sequence
from hashlib import sha256

import pytest

from rag_hallucination_detection_tester import Answer, Case, Failure, Verdict, evaluate
from rag_hallucination_detection_tester.measure import measure

CASES = [Case(f"{n}", "qa", f"c{n}", f"q{n}", f"a{n}", n % 2 == 0) for n in range(20)]


def test_the_order_says_nothing_about_the_label() -> None:
    seen: list[str] = []

    def ask(cases: Sequence[Case]) -> list[Answer]:
        seen.extend(case.id for case in cases)
        return [Verdict(1.0 if case.id == "3" else 0.0) for case in cases]

    report = measure(ask, CASES, 0.5)
    assert seen == sorted(
        (case.id for case in CASES), key=lambda name: sha256(name.encode()).hexdigest()
    )
    assert [wrong.id for wrong in report.false_alarms] == ["3"]
    assert {wrong.id for wrong in report.missed} == {str(n) for n in range(0, 20, 2)}


def test_a_function_gets_context_question_and_answer() -> None:
    asked: list[tuple[str, str, str]] = []

    def check(*given: str) -> object:
        asked.append((given[0], given[1], given[2]))
        return [given[2]] if given[2] == "a2" else []

    report = evaluate(check, CASES)
    assert sorted(asked) == sorted((c.context, c.question, c.answer) for c in CASES)
    assert (report.rows[0].rates.found, report.rows[0].rates.flagged) == (1, 1)


def test_a_wrong_threshold_is_told_before_anything_is_asked() -> None:
    asked: list[str] = []
    with pytest.raises(ValueError, match=r"^The threshold is not from 0 to 1\.$"):
        evaluate(lambda _c, _q, a: asked.append(a), CASES, threshold=50)
    assert asked == []


def test_two_cases_with_one_id_are_refused() -> None:
    with pytest.raises(ValueError, match=r"^Two cases have the id 5$"):
        evaluate(lambda *_: True, [*CASES, CASES[5]])


def test_reasons_come_back_to_the_right_case() -> None:
    def ask(cases: Sequence[Case]) -> list[Answer]:
        return [Failure(f"no {case.id}") for case in cases]

    report = measure(ask, CASES, 0.5)
    assert all(reason == f"no {name}" for name, reason in report.unanswered)
    assert len(report.unanswered) == 20


def test_ragtruth_is_the_default(ragtruth: list[Case]) -> None:
    report = evaluate(lambda *_: True)
    assert report.rows[-1].answers == len(ragtruth)
    assert report.rows[-1].rates.recall == 1.0


def test_no_cases_are_told() -> None:
    with pytest.raises(ValueError, match=r"^There are no cases$"):
        evaluate(lambda *_: True, [])

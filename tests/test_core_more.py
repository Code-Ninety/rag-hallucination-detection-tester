import json

import pytest

from rag_hallucination_detection_tester import Answer, Case, Failure, Mark, Verdict
from rag_hallucination_detection_tester.core.answers import (
    MAX_SPANS,
    TOO_MANY,
    UNUSABLE,
    read_answer,
)
from rag_hallucination_detection_tester.core.baselines import words
from rag_hallucination_detection_tester.core.cases import MAX_TEXT, parse_cases, turn
from rag_hallucination_detection_tester.core.scores import score
from rag_hallucination_detection_tester.core.show import as_json, as_text
from rag_hallucination_detection_tester.core.spans import Quotes


def case(name: str, *marks: Mark, task: str = "qa", made_up: bool = False) -> Case:
    return Case(name, task, "c", "q", "0123456789", made_up or bool(marks), marks)


def test_the_reasons_are_said_in_our_words() -> None:
    assert (
        Failure(
            "the answer is not true, false, a number from 0 to 1 or a list of quotes and positions"
        )
        == UNUSABLE
    )
    assert Failure("more than 1000 quotes and positions") == TOO_MANY
    assert read_answer(1.0, "x") == Verdict(1.0)


@pytest.mark.parametrize("place", [{"start": True, "end": 3}, {"start": 0, "end": True}])
def test_true_is_not_a_position(place: object) -> None:
    assert read_answer([place], "0123") == UNUSABLE


def test_an_exact_quote_at_the_start_keeps_its_blanks() -> None:
    assert Quotes(" a").find(" a") == (0, 2)
    assert Quotes(" Ab").find("ab") == (1, 3)


def test_a_sentence_is_marked_from_half_unknown_words_on() -> None:
    assert words("one two three", "", "one two three four five.") == []
    assert words("one two", "", "one two three four.") == [{"start": 0, "end": 19}]


def test_half_a_character_can_be_in_an_id() -> None:
    assert len(turn("\udcff")) == 32


def test_the_longest_text_and_the_longest_list_are_taken() -> None:
    line = {"context": "c" * MAX_TEXT, "answer": "a", "made_up": ["a"] * MAX_SPANS}
    [read] = parse_cases(json.dumps(line).encode(), "x")
    assert (len(read.context), read.made_up) == (MAX_TEXT, True)


def test_every_case_needs_one_answer() -> None:
    with pytest.raises(ValueError, match="shorter"):
        score([case("1"), case("2")], [Verdict(0.0)], 0.5)


def test_cases_without_an_answer_are_in_turn_order() -> None:
    names = [str(number) for number in range(8)]
    report = score([case(name) for name in names], [Failure("x")] * 8, 0.5)
    assert [name for name, _ in report.unanswered] == sorted(names, key=turn)


def test_an_empty_list_is_not_flagged_at_any_threshold() -> None:
    cases = [case("1", made_up=True), case("2")]
    report = score(cases, [Verdict(0.0, ()), Verdict(0.5)], 0.5)
    assert report.best
    assert (report.best.threshold, report.best.rates.flagged) == (0.5, 1)


def test_lists_alone_can_be_the_best_choice() -> None:
    cases = [case("1", made_up=True), case("2")]
    report = score(cases, [Verdict(1.0, ((0, 1),)), Verdict(0.5)], 0.5)
    assert report.best
    assert (report.best.threshold, report.best.rates.flagged) == (1.0, 1)


def test_columns_grow_with_a_long_task_name() -> None:
    cases = [case("1", task="t" * 30), case("2")]
    lines = as_text(score(cases, [Verdict(0.0)] * 2, 0.5), cases).splitlines()
    assert lines[0].startswith("Answers" + " " * 26 + " made up")
    assert lines[1].startswith("  " + "t" * 30 + " " + " " * 7 + "0")
    short = [case("1")]
    header = as_text(score(short, [Verdict(0.0)], 0.5), short).splitlines()[0]
    assert header.startswith("Answers" + " " * 10 + "made up")


def test_shares_and_reasons_in_the_text() -> None:
    mark = Mark(0, 4, "Subtle Conflict")
    cases = [case("1", mark), case("2", mark), case("3")]
    answers: list[Answer] = [Verdict(1.0), Verdict(0.0), Failure("HTTP 503")]
    text = as_text(score(cases, answers, 0.5), cases)
    assert "1 of 2       50.0%" in text
    assert "F1 of 100.0%." in text
    assert "\nWithout an answer\n  1 x HTTP 503\n" in text


def test_three_examples_unless_told_otherwise() -> None:
    cases = [case(str(number), made_up=True) for number in range(5)]
    text = as_text(score(cases, [Verdict(0.0)] * 5, 0.5), cases)
    assert "Missed, 3 of 5" in text


@pytest.mark.parametrize(("size", "end"), [(200, '"'), (201, '..."')])
def test_only_longer_texts_are_cut(size: int, end: str) -> None:
    cases = [Case("1", "qa", "c", "q", "é" * size, True, ())]
    text = as_text(score(cases, [Verdict(0.0)], 0.5), cases)
    assert f'    "{"é" * 200}{end}\n' in text


def test_json_is_indented_by_two() -> None:
    cases = [case("1")]
    assert as_json(score(cases, [Verdict(0.0)], 0.5)).startswith('{\n  "threshold"')


def test_words_are_compared_in_lower_case_only() -> None:
    # Upper case would make these two the same word.
    assert words("stra\u00dfe", "", "strasse") == [{"start": 0, "end": 7}]


def test_a_false_alarm_has_no_note() -> None:
    cases = [case("1")]
    text = as_text(score(cases, [Verdict(1.0)], 0.5), cases)
    assert "False alarms, 1 of 1" in text
    assert "Note" not in text


def test_a_backslash_is_shown_as_it_is() -> None:
    cases = [Case("1", "qa", "c", "q", "a\\b", True, ())]
    text = as_text(score(cases, [Verdict(0.0)], 0.5), cases)
    assert '    "a\\b"\n' in text

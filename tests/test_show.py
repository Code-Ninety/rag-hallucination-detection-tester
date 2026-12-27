import json

from hypothesis import given
from hypothesis import strategies as st

from rag_hallucination_detection_tester import Answer, Case, Failure, Mark, Verdict
from rag_hallucination_detection_tester.core.scores import Report, score
from rag_hallucination_detection_tester.core.show import as_json, as_text

NAME = "rag-hallucination-detection-tester"
CASES = [
    Case(
        "7",
        "qa",
        "c",
        "q",
        "It opens at 9 on Mondays.",
        True,
        (Mark(12, 13, "Evident Conflict", "Original: 8\nGenerated: 9", implicit_true=True),),
    ),
    Case("8", "summary", "c", "q", "All is well.\x1b[31m", made_up=False),
]
NO = Verdict(0.0, ())


def lines(text: str) -> list[str]:
    return [" ".join(line.split()) for line in text.splitlines()]


def report(*answers: Answer, threshold: float = 0.5) -> Report:
    return score(CASES, answers, threshold)


def test_the_whole_text() -> None:
    answers = (NO, Verdict(1.0, ((0, 3), (12, 17)), 1))
    assert lines(as_text(report(*answers), CASES)) == [
        "Answers made up flagged found precision recall F1",
        "qa 1 0 0 - 0.0% 0.0%",
        "summary 0 1 0 0.0% - 0.0%",
        "all 1 1 0 0.0% 0.0% 0.0%",
        "Flagging every answer would give an F1 of 66.7%.",
        "",
        "Characters made up flagged found precision recall F1",
        "qa 1 0 0 - 0.0% 0.0%",
        "summary 0 8 0 0.0% - 0.0%",
        "all 1 8 0 0.0% 0.0% 0.0%",
        "",
        "Found, by kind",
        "Evident Conflict 0 of 1 0.0%",
        "",
        "Quotes that are not in the answer: 1",
        "",
        "Missed, 1 of 1",
        "7 qa Evident Conflict (true, but not in the context)",
        '"9"',
        "Note: Original: 8 Generated: 9",
        "False alarms, 1 of 1",
        "8 summary",
        '"All"',
        f"See one whole: {NAME} show 7",
    ]


def test_columns_stand_under_their_names() -> None:
    first, second = as_text(report(NO, NO), CASES).splitlines()[:2]
    assert len(first) == len(second)


def test_answers_that_are_missing() -> None:
    text = as_text(report(Failure("HTTP 503"), NO), CASES)
    assert "all 0 0 0 - - - 1 without answer" in lines(text)
    assert "1 x HTTP 503" in lines(text)
    assert "Flagging every answer" not in text


def test_the_best_threshold_and_the_limits() -> None:
    result = report(Verdict(0.123456789), Verdict(0.1))
    text = lines(as_text(result, CASES, 0, ["recall 0.0%, the limit is 5%"]))
    assert "Best threshold: 0.123456789, precision 100.0%, recall 100.0%, F1 100.0%" in text
    assert "Choose it on answers you do not report, such as --split train." in text
    assert "recall 0.0%, the limit is 5%" in text
    assert not any(line.startswith(("Missed", "False alarms", "See")) for line in text)


def test_a_false_alarm_without_places_shows_score_and_start() -> None:
    text = lines(as_text(report(NO, Verdict(0.75)), CASES))
    place = text.index("8 summary score 0.75")
    assert text[place + 1] == '"All is well.\\x1b[31m"'


def test_long_texts_are_cut_and_examples_counted() -> None:
    cases = [Case(f"mine:{n}", "own", "", "", "y" * 300, made_up=False) for n in range(5)]
    result = score(cases, [Verdict(1.0)] * 5, 0.5)
    text = lines(as_text(result, cases, 2))
    assert "False alarms, 2 of 5" in text
    assert text.count('"' + "y" * 200 + '..."') == 2
    # "show" knows RAGTruth only.
    assert not any("See one whole" in line for line in text)


@given(st.text(min_size=1, max_size=300), st.text(max_size=300))
def test_nothing_reaches_the_terminal_that_steers_it(answer: str, note: str) -> None:
    cases = [Case("1", "qa", "", "", answer, True, (Mark(0, len(answer), "k", note),))]
    text = as_text(score(cases, [NO], 0.5), cases)
    assert all(char.isprintable() or char == "\n" for char in text)
    assert text.encode()


def test_json_holds_ids_and_no_texts() -> None:
    result = report(NO, Verdict(1.0, ((0, 3),), 1))
    text = as_json(result)
    found = json.loads(text)
    assert found["rows"][2] == {
        "name": "all",
        "answers": 2,
        "unanswered": 0,
        "made_up": 1,
        "flagged": 1,
        "found": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert found["characters"][1]["recall"] is None
    assert found["kinds"] == [{"name": "Evident Conflict", "answers": 1, "found": 0}]
    assert found["missed"] == [{"id": "7", "score": 0.0, "spans": []}]
    assert found["false_alarms"] == [{"id": "8", "score": 1.0, "spans": [[0, 3]]}]
    assert (found["unanswered"], found["quotes_not_found"], found["best"]) == ([], 1, None)
    assert found["threshold"] == 0.5
    assert "opens" not in text
    assert "Original" not in text


def test_json_of_scores() -> None:
    found = json.loads(as_json(report(Verdict(0.7), Failure("x"))))
    assert found["characters"] is None
    assert found["unanswered"] == [{"id": "8", "reason": "x"}]
    best = json.loads(as_json(report(Verdict(0.7), Verdict(0.1))))["best"]
    assert best == {
        "threshold": 0.7,
        "made_up": 1,
        "flagged": 1,
        "found": 1,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }

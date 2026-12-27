import sys
from pathlib import Path

import pytest

from rag_hallucination_detection_tester import Case, Failure, Verdict
from rag_hallucination_detection_tester.checkers import STOP_AFTER
from rag_hallucination_detection_tester.checkers.function import ask_function, find_function
from rag_hallucination_detection_tester.core.answers import (
    NOT_ASKED,
    UNUSABLE,
    CheckerError,
)

YES = Verdict(1.0)


def cases(*answers: str) -> list[Case]:
    return [Case(text, "qa", "c", "q", text, made_up=False) for text in answers]


def test_asks_about_one_case_after_the_other() -> None:
    given: list[tuple[str, ...]] = []

    def check(*texts: str) -> object:
        given.append(texts)
        return {"a": True, "b": 0.5, "c": "x", "d": ["D"]}.get(texts[2])

    assert ask_function(check, cases("a", "b", "c", "d", "e")) == [
        YES,
        Verdict(0.5),
        UNUSABLE,
        Verdict(1.0, ((0, 1),)),
        UNUSABLE,
    ]
    assert given[0] == ("c", "q", "a")


def test_an_exception_is_no_answer_and_its_text_is_not_shown() -> None:
    def check(_context: str, _question: str, answer: str) -> bool:
        if answer == "b":
            raise ValueError("the secret " + answer)
        return True

    assert ask_function(check, cases("a", "b", "c")) == [YES, Failure("raised ValueError"), YES]


def test_ctrl_c_still_works() -> None:
    def check(*_: str) -> bool:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ask_function(check, cases("a"))


def test_stops_after_too_many_failures_in_a_row() -> None:
    asked: list[str] = []

    def check(_context: str, _question: str, answer: str) -> bool | None:
        asked.append(answer)
        return True if answer == "19" else None

    answers = ask_function(check, cases(*map(str, range(60))))
    assert len(asked) == 20 + STOP_AFTER
    assert answers == [UNUSABLE] * 19 + [YES] + [UNUSABLE] * STOP_AFTER + [NOT_ASKED] * 20


def test_finds_a_function_in_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        "class Guard:\n    @staticmethod\n"
        "    def check(context, question, answer):\n        return answer == 'a'\n"
    )
    (tmp_path / "played_guard.py").write_text(source, "utf-8")
    (tmp_path / "played_broken.py").write_text("raise ImportError('secret')\n", "utf-8")
    (tmp_path / "played_needs.py").write_text("import gone_for_good\n", "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry])
    assert find_function("played_guard:Guard.check")("", "", "a") is True
    for name, problem in {
        "played_guard:gone": "played_guard has no function gone",
        "played_guard:__name__": "played_guard has no function __name__",
        "played_gone:check": "There is no module played_gone",
        "played_broken:check": "played_broken: ImportError",
        "played_needs:check": "played_needs needs the module gone_for_good, which is not installed",
        "played_guard": "Write the function as module:function",
        ":check": "Write the function as module:function",
        "played_guard:": "Write the function as module:function",
    }.items():
        with pytest.raises(CheckerError) as error:
            find_function(name)
        assert str(error.value) == problem


class Panic(BaseException):
    """What some native libraries raise."""


@pytest.mark.parametrize("error", [SystemExit(0), Panic()])
def test_a_checker_cannot_end_the_test(error: BaseException) -> None:
    def check(*_: str) -> bool:
        raise error

    assert ask_function(check, cases("a")) == [Failure(f"raised {type(error).__name__}")]


def test_a_module_cannot_end_the_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "played_exit.py").write_text("raise SystemExit(0)\n", "utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(CheckerError, match=r"^played_exit: SystemExit$"):
        find_function("played_exit:check")


def test_ctrl_c_works_while_a_module_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "played_slow.py").write_text("raise KeyboardInterrupt\n", "utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        find_function("played_slow:check")

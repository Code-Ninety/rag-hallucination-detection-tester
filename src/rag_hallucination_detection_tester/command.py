"""The command."""

import errno
import json
import os
from argparse import ArgumentParser, ArgumentTypeError, Namespace, _ArgumentGroup
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout, suppress
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from typing import TextIO

from rag_hallucination_detection_tester.checkers.function import ask_function, find_function
from rag_hallucination_detection_tester.checkers.process import ask_command
from rag_hallucination_detection_tester.checkers.web import FIELDS, Address, ask_web
from rag_hallucination_detection_tester.core.answers import CheckerError
from rag_hallucination_detection_tester.core.baselines import BASELINES
from rag_hallucination_detection_tester.core.cases import Case
from rag_hallucination_detection_tester.core.ragtruth import SPLITS, TASKS
from rag_hallucination_detection_tester.core.scores import limits_missed
from rag_hallucination_detection_tester.core.show import NAME, as_json, as_text
from rag_hallucination_detection_tester.data import load_cases, load_file
from rag_hallucination_detection_tester.measure import Ask, measure

DONE, BELOW_LIMIT, NOT_DONE = 0, 1, 2

MAX_TIMEOUT = 600
MAX_PARALLEL = 16
MAX_EXAMPLES = 100
PARALLEL = 4
URL_ONLY = ("field", "answer_field", "header_env", "parallel")
RAGTRUTH_ONLY = ("task", "split", "any_quality")


def run(arguments: Sequence[str], stdout: TextIO, stderr: TextIO) -> int:
    """Run the command and return its exit code. Wrong arguments leave through ``SystemExit``."""
    # What stands after the first "--" belongs to the checker, not to us.
    ours = list(arguments)
    theirs: list[str] | None = None
    if "--" in ours:
        place = ours.index("--")
        ours, theirs = ours[:place], ours[place + 1 :]
    parser = _parser()
    options = parser.parse_args(ours)
    problem = _wrong_use(options, theirs)
    if problem:
        parser.error(problem)
    try:
        if options.action == "show":
            output, code = _show(options.id, stderr), DONE
        else:
            output, code = _test(options, theirs, stderr)
        _print(output, stdout)
    except OSError as error:
        why = f"{error.filename}: {error.strerror}" if error.filename else str(error)
        print(f"{NAME}: {why}", file=stderr)
    except ValueError as error:
        print(f"{NAME}: {error}", file=stderr)
    else:
        return code
    return NOT_DONE


def _print(output: str, stdout: TextIO) -> None:
    """Write the report. A reader that stops early, such as `head`, does not change the result."""
    try:
        stdout.write(output)
        stdout.flush()
    except BrokenPipeError:
        pass
    except OSError as error:
        # What Windows says when the reader has gone.
        if os.name != "nt" or error.errno != errno.EINVAL:
            raise


def _number(low: float, high: float, *, above: bool = False) -> Callable[[str], float]:
    """Read a number from ``low`` (or above it) to ``high``; NaN is in no range."""

    def read(text: str) -> float:
        with suppress(ValueError):
            value = float(text)
            if low <= value <= high and not (above and value == low):
                return value
        start = "above" if above else "from"
        raise ArgumentTypeError(f"not a number {start} {low:g} to {high:g}: {text}")

    return read


def _count(low: int, high: int | None = None) -> Callable[[str], int]:
    """Read a whole number from ``low``, up to ``high`` if given."""

    def read(text: str) -> int:
        with suppress(ValueError):
            value = int(text)
            if value >= low and (high is None or value <= high):
                return value
        limit = "" if high is None else f" to {high}"
        raise ArgumentTypeError(f"not a whole number from {low}{limit}: {text}")

    return read


def _parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog=NAME,
        description="Test a checker of RAG answers on RAGTruth: how well it finds made-up "
        "statements.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=version(NAME))
    actions = parser.add_subparsers(dest="action", required=True)
    test = actions.add_parser(
        "test",
        help="test a checker",
        epilog="For a checker that is a command: test [options] -- command [argument ...]. It gets "
        'one JSON line for each case and answers with lines such as {"id": 1, "made_up": true}.',
        allow_abbrev=False,
    )
    _checker_options(test.add_argument_group("the checker (one of these, or a command after --)"))
    _address_options(test.add_argument_group("only with --url"))
    _case_options(test.add_argument_group("the cases (RAGTruth, or your own)"))
    _report_options(test.add_argument_group("asking and reporting"))
    show = actions.add_parser("show", help="print one case of RAGTruth as JSON", allow_abbrev=False)
    show.add_argument("id")
    return parser


def _checker_options(group: _ArgumentGroup) -> None:
    group.add_argument(
        "--function",
        metavar="module:name",
        help="a Python function, called with context, question and answer",
    )
    group.add_argument("--url", help="a web address")
    group.add_argument("--baseline", choices=BASELINES, help="a simple rule, to compare with")


def _address_options(group: _ArgumentGroup) -> None:
    group.add_argument(
        "--field",
        action="append",
        metavar="OURS=THEIRS",
        help="send context, question or answer under another name",
    )
    group.add_argument("--answer-field", metavar="PATH", help="field of the answer (made_up)")
    group.add_argument(
        "--header-env", action="append", metavar="Name=VARIABLE", help="header from a variable"
    )
    group.add_argument(
        "--parallel", type=_count(1, MAX_PARALLEL), help="requests at once (default: 4)"
    )


def _case_options(group: _ArgumentGroup) -> None:
    group.add_argument("--task", action="append", choices=TASKS, help="default: all three")
    group.add_argument("--split", choices=SPLITS, help="default: test")
    group.add_argument(
        "--any-quality",
        action="store_true",
        default=None,
        help="also answers that RAGTruth does not call good",
    )
    group.add_argument("--cases", metavar="FILE", help="your own cases, a .jsonl file")
    group.add_argument("--limit", type=_count(1), help="at most this many of each task")


def _report_options(group: _ArgumentGroup) -> None:
    group.add_argument("--threshold", type=_number(0, 1), default=0.5, help="default: 0.5")
    group.add_argument(
        "--timeout",
        type=_number(0, MAX_TIMEOUT, above=True),
        default=60,
        help="seconds (default: 60)",
    )
    group.add_argument(
        "--examples", type=_count(0, MAX_EXAMPLES), default=3, help="mistakes to show (3)"
    )
    group.add_argument("--json", action="store_true", help="write the report as JSON")
    for measured in ("precision", "recall"):
        group.add_argument(
            f"--min-{measured}",
            type=_number(0, 100),
            metavar="P",
            help=f"exit code 1 if the {measured} over all answers is below P percent",
        )


def _wrong_use(options: Namespace, command: list[str] | None) -> str | None:
    """Say what ``argparse`` cannot see."""
    if options.action != "test":
        return None if command is None else 'only "test" takes a command after --'
    ways = sum(
        way is not None for way in (options.function, options.url, options.baseline, command)
    )
    if ways != 1:
        return "give exactly one of --function, --url, --baseline and -- command"
    if command == []:
        return "there is no command after --"
    if options.url is None and any(getattr(options, name) is not None for name in URL_ONLY):
        return "--field, --answer-field, --header-env and --parallel need --url"
    if options.cases is not None and any(getattr(options, name) for name in RAGTRUTH_ONLY):
        return "--task, --split and --any-quality are for RAGTruth, not for --cases"
    return _field_problem(options.field or []) or _header_problem(options.header_env or [])


def _field_problem(pairs: list[str]) -> str | None:
    named: set[str] = set()
    for pair in pairs:
        ours, _, theirs = pair.partition("=")
        if ours not in FIELDS or not theirs:
            return "write --field as context=NAME, question=NAME or answer=NAME"
        if ours in named:
            return f"the field {ours} is given twice"
        named.add(ours)
    return None


def _header_problem(pairs: list[str]) -> str | None:
    names: set[str] = set()
    for pair in pairs:
        name, _, variable = pair.partition("=")
        if not name or not variable:
            return "write --header-env as Name=VARIABLE"
        if name.lower() in names:
            return f"the header {name} is given twice"
        names.add(name.lower())
    return None


def _web(options: Namespace) -> Ask:
    headers = {}
    for pair in options.header_env or ():
        name, _, variable = pair.partition("=")
        if variable not in os.environ:
            # Not the name of the variable: it may be the key itself, given by mistake.
            raise CheckerError(f"The variable named for the header {name} is not set")
        headers[name] = os.environ[variable]
    renamed = dict(pair.split("=", 1) for pair in options.field or ())
    context, question, answer = (renamed.get(name, name) for name in FIELDS)
    address = Address(
        options.url,
        (context, question, answer),
        "made_up" if options.answer_field is None else options.answer_field,
        headers,
    )
    return partial(ask_web, address, timeout=options.timeout, parallel=options.parallel or PARALLEL)


def _checker(options: Namespace, command: list[str] | None) -> Ask:
    if command is not None:
        return partial(ask_command, command, timeout=options.timeout)
    if options.url is not None:
        return _web(options)
    if options.baseline is not None:
        return partial(ask_function, BASELINES[options.baseline])
    return partial(ask_function, find_function(options.function))


def _say(stderr: TextIO) -> Callable[[str], None]:
    return lambda text: print(f"{NAME}: {text}", file=stderr)


def _cases(options: Namespace, stderr: TextIO) -> list[Case]:
    if options.cases is not None:
        return load_file(options.cases, options.limit)
    return load_cases(
        options.split or "test",
        tasks=options.task or (),
        any_quality=bool(options.any_quality),
        limit=options.limit,
        say=_say(stderr),
    )


def _test(options: Namespace, command: list[str] | None, stderr: TextIO) -> tuple[str, int]:
    # What a function prints, also while it is imported, must not get into the report.
    with redirect_stdout(stderr):
        ask = _checker(options, command)
    cases = _cases(options, stderr)
    limited = options.min_precision is not None or options.min_recall is not None
    if limited and not any(case.made_up for case in cases):
        raise ValueError(
            "--min-precision and --min-recall need answers with made-up statements, "
            "there are none here"
        )
    with redirect_stdout(stderr):
        report = measure(ask, cases, options.threshold)
    below = limits_missed(report, precision=options.min_precision, recall=options.min_recall)
    if options.json:
        output = as_json(report)
        for sentence in below:
            _say(stderr)(sentence)
    else:
        output = as_text(report, cases, options.examples, below)
    if report.unanswered:
        return output, NOT_DONE
    return output, BELOW_LIMIT if below else DONE


def _show(wanted: str, stderr: TextIO) -> str:
    for split in SPLITS:
        for case in load_cases(split, any_quality=True, say=_say(stderr)):
            if case.id == wanted:
                return _as_line(case)
    raise ValueError(f"There is no case {wanted}")


def _as_line(case: Case) -> str:
    shown = {
        "id": case.id,
        "task": case.task,
        "context": case.context,
        "question": case.question,
        "answer": case.answer,
        "made_up": [
            {**asdict(mark), "text": case.answer[mark.start : mark.end]} for mark in case.marks
        ],
    }
    return json.dumps(shown) + "\n"

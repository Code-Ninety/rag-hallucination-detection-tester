"""Writes a report as text or JSON."""

import json
from collections import Counter
from collections.abc import Sequence

from rag_hallucination_detection_tester.core.cases import Case
from rag_hallucination_detection_tester.core.scores import Rates, Report, Row, Wrong

NAME = "rag-hallucination-detection-tester"
SHOWN = 200  # characters of a text in an example


def as_text(
    report: Report, cases: Sequence[Case], examples: int = 3, missed: Sequence[str] = ()
) -> str:
    """Write the report for people; ``missed`` are the limits it stays below."""
    sections = [
        _answers(report),
        _characters(report),
        _kinds(report),
        _quotes(report),
        _reasons(report),
        list(missed),
        _best(report),
        _examples(report, cases, examples),
    ]
    return "\n\n".join("\n".join(section) for section in sections if section) + "\n"


def as_json(report: Report) -> str:
    """Write the report as JSON, with ids and without any text of a case."""
    best = report.best
    result = {
        "threshold": report.threshold,
        "rows": [_row(row, row.rates) for row in report.rows],
        "characters": [_row(row, row.characters) for row in report.rows if row.characters] or None,
        "kinds": [
            {"name": kind.name, "answers": kind.answers, "found": kind.found}
            for kind in report.kinds
        ],
        "missed": [_wrong(wrong) for wrong in report.missed],
        "false_alarms": [_wrong(wrong) for wrong in report.false_alarms],
        "unanswered": [{"id": case_id, "reason": reason} for case_id, reason in report.unanswered],
        "quotes_not_found": report.quotes_not_found,
        "best": None if best is None else {"threshold": best.threshold, **_rates(best.rates)},
    }
    return json.dumps(result, indent=2) + "\n"


def _rates(rates: Rates) -> dict[str, int | float | None]:
    return {
        "made_up": rates.made_up,
        "flagged": rates.flagged,
        "found": rates.found,
        "precision": rates.precision,
        "recall": rates.recall,
        "f1": rates.f1,
    }


def _row(row: Row, rates: Rates) -> dict[str, object]:
    head = {"name": row.name, "answers": row.answers, "unanswered": row.unanswered}
    return {**head, **_rates(rates)}


def _wrong(wrong: Wrong) -> dict[str, object]:
    return {"id": wrong.id, "score": wrong.score, "spans": wrong.spans}


def _percent(share: float | None) -> str:
    return "-" if share is None else f"{share:.1%}"


def _table(title: str, rows: Sequence[tuple[str, Rates, int]]) -> list[str]:
    width = max(16, *(len(name) + 3 for name, _, _ in rows))
    header = (
        f"{title:<{width}}{'made up':>8}{'flagged':>9}{'found':>8}"
        f"{'precision':>11}{'recall':>8}{'F1':>8}"
    )
    lines = [header]
    for name, rates, unanswered in rows:
        line = (
            f"{'  ' + name:<{width}}{rates.made_up:>8}{rates.flagged:>9}{rates.found:>8}"
            f"{_percent(rates.precision):>11}{_percent(rates.recall):>8}{_percent(rates.f1):>8}"
        )
        if unanswered:
            line += f"  {unanswered} without answer"
        lines.append(line)
    return lines


def _answers(report: Report) -> list[str]:
    lines = _table("Answers", [(row.name, row.rates, row.unanswered) for row in report.rows])
    last = report.rows[-1]
    made_up = last.rates.made_up
    if made_up:
        everything = Rates(made_up, last.answers - last.unanswered, made_up)
        lines.append(f"Flagging every answer would give an F1 of {_percent(everything.f1)}.")
    return lines


def _characters(report: Report) -> list[str]:
    rows = [(row.name, row.characters, 0) for row in report.rows if row.characters]
    return _table("Characters", rows) if rows else []


def _kinds(report: Report) -> list[str]:
    if not report.kinds:
        return []
    return ["Found, by kind"] + [
        f"  {_clean(kind.name):<24}{kind.found:>6} of {kind.answers:<6}"
        f"{_percent(kind.found / kind.answers):>7}"
        for kind in report.kinds
    ]


def _quotes(report: Report) -> list[str]:
    if not report.quotes_not_found:
        return []
    return [f"Quotes that are not in the answer: {report.quotes_not_found}"]


def _reasons(report: Report) -> list[str]:
    counted = Counter(reason for _, reason in report.unanswered)
    if not counted:
        return []
    return ["Without an answer"] + [
        f"  {number} x {_clean(reason)}" for reason, number in counted.most_common()
    ]


def _best(report: Report) -> list[str]:
    best = report.best
    if best is None:
        return []
    figures = (
        f"Best threshold: {best.threshold}, precision {_percent(best.rates.precision)}, "
        f"recall {_percent(best.rates.recall)}, F1 {_percent(best.rates.f1)}"
    )
    return [figures, "Choose it on answers you do not report, such as --split train."]


def _examples(report: Report, cases: Sequence[Case], examples: int) -> list[str]:
    by_id = {case.id: case for case in cases}
    lines: list[str] = []
    shown: list[str] = []
    for title, wrong_ones, missed in (
        ("Missed", report.missed, True),
        ("False alarms", report.false_alarms, False),
    ):
        chosen = wrong_ones[:examples]
        if chosen:
            lines.append(f"{title}, {len(chosen)} of {len(wrong_ones)}")
        for wrong in chosen:
            lines.extend(_example(by_id[wrong.id], wrong, missed=missed))
            shown.append(wrong.id)
    # "show" knows the ids of RAGTruth, which are numbers; ours hold a colon.
    official = next((case_id for case_id in shown if case_id.isdecimal()), None)
    if official:
        lines.append(f"See one whole: {NAME} show {official}")
    return lines


def _example(case: Case, wrong: Wrong, *, missed: bool) -> list[str]:
    head = f"  {_clean(case.id)}  {case.task}"
    if wrong.score not in (0, 1):
        head += f"  score {wrong.score}"
    text = case.answer
    note = case.marks[0].note if missed and case.marks else ""
    if missed and case.marks:
        mark = case.marks[0]
        text = case.answer[mark.start : mark.end]
        if mark.kind:
            head += f"  {_clean(mark.kind)}"
        if mark.implicit_true:
            head += " (true, but not in the context)"
    elif not missed and wrong.spans:
        start, end = wrong.spans[0]
        text = case.answer[start:end]
    lines = [head, f'    "{_cut(text)}"']
    if note:
        lines.append(f"    Note: {_cut(note)}")
    return lines


def _cut(text: str) -> str:
    return _clean(text[:SHOWN]) + ("..." if len(text) > SHOWN else "")


def _clean(text: str) -> str:
    """Make a text of a case harmless for a terminal: one line, nothing that steers it."""
    return "".join(
        character if character.isprintable() else repr(character)[1:-1]
        for character in " ".join(text.splitlines())
    )

"""Counts right and wrong answers."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from rag_hallucination_detection_tester.core.answers import Answer, Failure, Verdict
from rag_hallucination_detection_tester.core.cases import Case, turn
from rag_hallucination_detection_tester.core.spans import Span, length, merge, overlap

# The kinds of label of RAGTruth, in the order of its authors.
KINDS = (
    "Evident Conflict",
    "Subtle Conflict",
    "Evident Baseless Info",
    "Subtle Baseless Info",
)
Checked = list[tuple[Case, Verdict]]


@dataclass(frozen=True, slots=True)
class Rates:
    """Counts of answers or of characters. A rate is ``None`` when its divisor is 0."""

    made_up: int
    flagged: int
    found: int

    @property
    def precision(self) -> float | None:
        """Give the share of the flagged ones that are made up."""
        return _share(self.found, self.flagged)

    @property
    def recall(self) -> float | None:
        """Give the share of the made-up ones that are flagged."""
        return _share(self.found, self.made_up)

    @property
    def f1(self) -> float | None:
        """Give the harmonic mean of the two."""
        return _share(2 * self.found, self.flagged + self.made_up)


@dataclass(frozen=True, slots=True)
class Row:
    """One task, or ``all``. ``answers`` counts those without an answer too, the rates do not."""

    name: str
    answers: int
    unanswered: int
    rates: Rates
    characters: Rates | None


@dataclass(frozen=True, slots=True)
class Kind:
    """Answers with at least one label of this kind, and how many of them were flagged."""

    name: str
    answers: int
    found: int


@dataclass(frozen=True, slots=True)
class Wrong:
    """A missed answer or a false alarm, with what the checker said."""

    id: str
    score: float
    spans: tuple[Span, ...]


@dataclass(frozen=True, slots=True)
class Best:
    """The threshold with the highest F1."""

    threshold: float
    rates: Rates


@dataclass(frozen=True, slots=True)
class Report:
    """The result. ``missed``, ``false_alarms`` and ``unanswered`` are sorted by ``turn``."""

    threshold: float
    rows: tuple[Row, ...]
    kinds: tuple[Kind, ...]
    missed: tuple[Wrong, ...]
    false_alarms: tuple[Wrong, ...]
    unanswered: tuple[tuple[str, str], ...]
    quotes_not_found: int
    best: Best | None


def check_threshold(threshold: float) -> None:
    """Raise ``ValueError`` for a threshold that is not from 0 to 1."""
    # Not-a-number fails this comparison too.
    if not 0 <= threshold <= 1:
        raise ValueError("The threshold is not from 0 to 1.")


def score(cases: Sequence[Case], answers: Sequence[Answer], threshold: float) -> Report:
    """Compare the answers of the checker with the marks."""
    check_threshold(threshold)
    checked: Checked = []
    unanswered: list[tuple[str, str]] = []
    for case, answer in zip(cases, answers, strict=True):
        if isinstance(answer, Failure):
            unanswered.append((case.id, answer.reason))
        else:
            checked.append((case, answer))
    by_turn = sorted(checked, key=lambda pair: turn(pair[0].id))
    return Report(
        threshold=threshold,
        rows=_rows(cases, checked, threshold),
        kinds=_kinds(checked, threshold),
        missed=tuple(
            _wrong(case, verdict)
            for case, verdict in by_turn
            if case.made_up and not _is_flagged(verdict, threshold)
        ),
        false_alarms=tuple(
            _wrong(case, verdict)
            for case, verdict in by_turn
            if not case.made_up and _is_flagged(verdict, threshold)
        ),
        unanswered=tuple(sorted(unanswered, key=lambda open_case: turn(open_case[0]))),
        quotes_not_found=sum(verdict.lost for _, verdict in checked),
        best=None if unanswered else _best(checked),
    )


def limits_missed(
    report: Report, *, precision: float | None = None, recall: float | None = None
) -> tuple[str, ...]:
    """Say which limits (in percent) the last row stays below."""
    last = report.rows[-1].rates
    missed = []
    for name, limit, value, divisor in (
        ("precision", precision, last.precision, last.flagged),
        ("recall", recall, last.recall, last.made_up),
    ):
        if limit is None:
            continue
        # The limit as it is written: 161 of 250 is 64.4%, which no binary fraction is.
        if value is None or 100 * last.found < Fraction(str(limit)) * divisor:
            shown = "-" if value is None else f"{value:.1%}"
            missed.append(f"{name} {shown}, the limit is {limit:g}%")
    return tuple(missed)


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _is_flagged(verdict: Verdict, threshold: float) -> bool:
    # A list and false are said as they are; only true and a number meet the threshold.
    if verdict.spans is None:
        return verdict.score >= threshold
    return verdict.score > 0


def _wrong(case: Case, verdict: Verdict) -> Wrong:
    return Wrong(case.id, verdict.score, verdict.spans or ())


def _rows(cases: Sequence[Case], checked: Checked, threshold: float) -> tuple[Row, ...]:
    # Characters can only be compared if the checker and the people both gave places.
    places = bool(checked) and all(
        verdict.spans is not None and (case.marks or not case.made_up) for case, verdict in checked
    )
    totals = Counter(case.task for case in cases)
    by_task: dict[str, Checked] = {task: [] for task in totals}
    for case, verdict in checked:
        by_task[case.task].append((case, verdict))
    rows = [(task, totals[task], own) for task, own in by_task.items()]
    if len(rows) > 1:
        rows.append(("all", len(cases), checked))
    return tuple(
        Row(
            name,
            total,
            total - len(own),
            _count_answers(own, threshold),
            _count_characters(own) if places else None,
        )
        for name, total, own in rows
    )


def _count_answers(checked: Checked, threshold: float) -> Rates:
    pairs = [(case.made_up, _is_flagged(verdict, threshold)) for case, verdict in checked]
    return Rates(
        sum(made_up for made_up, _ in pairs),
        sum(flagged for _, flagged in pairs),
        sum(made_up and flagged for made_up, flagged in pairs),
    )


def _count_characters(checked: Checked) -> Rates:
    made_up = flagged = found = 0
    for case, verdict in checked:
        marked = merge((mark.start, mark.end) for mark in case.marks)
        spans = verdict.spans or ()
        made_up += length(marked)
        flagged += length(spans)
        found += overlap(marked, spans)
    return Rates(made_up, flagged, found)


def _kinds(checked: Checked, threshold: float) -> tuple[Kind, ...]:
    counted: dict[str, tuple[int, int]] = {}
    for case, verdict in checked:
        for name in dict.fromkeys(mark.kind for mark in case.marks if mark.kind):
            answers, found = counted.get(name, (0, 0))
            counted[name] = answers + 1, found + _is_flagged(verdict, threshold)
    # Those of the authors first, others in the order in which they came.
    order = sorted(counted, key=lambda name: KINDS.index(name) if name in KINDS else len(KINDS))
    return tuple(Kind(name, *counted[name]) for name in order)


def _best(checked: Checked) -> Best | None:
    """Find the score with the highest F1, the higher one of two that are equal."""
    made_up = sum(case.made_up for case, _ in checked)
    if not made_up or all(verdict.score in (0, 1) for _, verdict in checked):
        return None
    # Lists are flagged whatever the threshold; true and numbers one score after the other.
    fixed = [case for case, verdict in checked if verdict.spans is not None and verdict.score > 0]
    scored = sorted(
        ((verdict.score, case.made_up) for case, verdict in checked if verdict.spans is None),
        reverse=True,
    )
    thresholds = {value for value, _ in scored} | ({1.0} if fixed else set())
    flagged = len(fixed)
    found = sum(case.made_up for case in fixed)
    best: Best | None = None
    counted = 0
    for threshold in sorted(thresholds, reverse=True):
        while counted < len(scored) and scored[counted][0] >= threshold:
            flagged += 1
            found += scored[counted][1]
            counted += 1
        # found / (flagged + made_up) against the best so far, without rounding.
        if best is None or found * (best.rates.flagged + made_up) > best.rates.found * (
            flagged + made_up
        ):
            best = Best(threshold, Rates(made_up, flagged, found))
    return best

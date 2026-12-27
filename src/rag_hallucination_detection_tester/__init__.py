"""Measures how well a checker finds made-up statements in RAG answers, on RAGTruth."""

from rag_hallucination_detection_tester.core.answers import Answer, Failure, Verdict
from rag_hallucination_detection_tester.core.cases import Case, Mark
from rag_hallucination_detection_tester.core.scores import Best, Kind, Rates, Report, Row, Wrong
from rag_hallucination_detection_tester.core.show import as_json, as_text
from rag_hallucination_detection_tester.data import load_cases, load_file
from rag_hallucination_detection_tester.measure import evaluate

__all__ = [
    "Answer",
    "Best",
    "Case",
    "Failure",
    "Kind",
    "Mark",
    "Rates",
    "Report",
    "Row",
    "Verdict",
    "Wrong",
    "as_json",
    "as_text",
    "evaluate",
    "load_cases",
    "load_file",
]

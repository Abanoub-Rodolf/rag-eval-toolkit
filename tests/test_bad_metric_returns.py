"""A metric returning a non-numeric score must not crash the whole batch.

The documented contract (README, honest failure modes) is that a sample
that fails to score is excluded from averages and counted in errors.
"""
import pytest

from rag_eval import RAGEvaluator
from rag_eval.metrics.base import BaseMetric


class _Backend:
    model = "fake"

    def generate(self, prompt):
        return "SCORE: 0.8"


class _FixedMetric(BaseMetric):
    def __init__(self, name, value):
        super().__init__(name=name)
        self._value = value

    def score(self, row, backend):
        return self._value


ROWS = [{"question": "q", "context": "c", "answer": "a"}] * 2


def test_none_return_is_counted_as_error_not_crash():
    evaluator = RAGEvaluator(backend=_Backend())
    evaluator.add_metric(_FixedMetric("bad", None))
    evaluator.add_metric(_FixedMetric("good", 0.5))
    results = evaluator.evaluate(ROWS)
    assert results["averages"] == {"good": 0.5}
    assert results["errors"] == {"bad": 2, "good": 0}
    assert results["per_sample"]["bad"] == [None, None]


def test_non_numeric_string_return_is_counted_as_error_not_crash():
    evaluator = RAGEvaluator(backend=_Backend())
    evaluator.add_metric(_FixedMetric("bad", "abc"))
    evaluator.add_metric(_FixedMetric("good", 0.5))
    results = evaluator.evaluate(ROWS)
    assert results["averages"] == {"good": 0.5}
    assert results["errors"]["bad"] == 2

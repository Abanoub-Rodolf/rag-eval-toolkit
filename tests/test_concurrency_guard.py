"""max_concurrency must be a positive int, rejected at construction.

Semaphore(0) never releases, so 0 previously hung evaluate() forever
with no error. Invalid values fail fast in __init__ instead.
"""
import pytest

from rag_eval import RAGEvaluator
from rag_eval.metrics.base import BaseMetric


class _Backend:
    model = "fake"

    def generate(self, prompt):
        return "SCORE: 0.8"


class _Metric(BaseMetric):
    def __init__(self):
        super().__init__(name="m")

    def score(self, row, backend):
        return 0.5


@pytest.mark.parametrize("value", [0, -1, -100])
def test_non_positive_concurrency_raises_value_error(value):
    with pytest.raises(ValueError):
        RAGEvaluator(backend=_Backend(), max_concurrency=value)


@pytest.mark.parametrize("value", [2.5, "3", None, True])
def test_non_int_concurrency_raises_type_error(value):
    with pytest.raises(TypeError):
        RAGEvaluator(backend=_Backend(), max_concurrency=value)


def test_positive_concurrency_still_evaluates():
    evaluator = RAGEvaluator(backend=_Backend(), max_concurrency=1)
    evaluator.add_metric(_Metric())
    results = evaluator.evaluate(
        [{"question": "q", "context": "c", "answer": "a"}]
    )
    assert results["averages"] == {"m": 0.5}

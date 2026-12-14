"""A metric that raises StopIteration must be counted as a scoring error.

On Python 3.11 and older asyncio refuses to raise StopIteration into a
Future: set_exception raises TypeError, the wrapping future stays pending,
and gather never returns, so one generator-bodied metric hung the whole run
instead of failing it. evaluate() converts it where error counting lives.
"""
import logging

from rag_eval import RAGEvaluator
from rag_eval.metrics.base import BaseMetric


class _Backend:
    model = "fake"

    def generate(self, prompt):
        return "SCORE: 0.8"


class _StopIterationMetric(BaseMetric):
    def __init__(self):
        super().__init__(name="empty")

    def score(self, row, backend):
        return next(iter(()))  # a generator-bodied score that runs dry


class _GoodMetric(BaseMetric):
    def __init__(self):
        super().__init__(name="good")

    def score(self, row, backend):
        return 0.5


ROWS = [{"question": "q", "context": "c", "answer": "a"}] * 2


def test_stop_iteration_is_counted_as_an_error(caplog):
    evaluator = RAGEvaluator(backend=_Backend())
    evaluator.add_metric(_StopIterationMetric())
    evaluator.add_metric(_GoodMetric())
    with caplog.at_level(logging.ERROR, logger="rag_eval.evaluator"):
        results = evaluator.evaluate(ROWS)

    assert results["averages"] == {"good": 0.5}
    assert results["errors"] == {"empty": 2, "good": 0}
    assert results["per_sample"]["empty"] == [None, None]
    # the reason must be ours, not asyncio's: on 3.12 the unwrapped path reports
    # "StopIteration interacts badly with generators and cannot be raised into a Future"
    assert any("raised StopIteration" in r.getMessage() for r in caplog.records)

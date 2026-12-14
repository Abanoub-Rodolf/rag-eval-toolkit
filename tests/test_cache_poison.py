"""A non-finite cached score must be measured again, not fail forever.

A cached nan is served without calling the metric, so the finite check raises
and the row is counted as an error on every run, with no cache write to replace
it (the write only happens on success). The operator then hunts the judge
instead of the stale entry.
"""
import math

from rag_eval import RAGEvaluator
from rag_eval.metrics.base import BaseMetric
from rag_eval.utils.cache import EvaluationCache


class _Backend:
    model = "fake"

    def generate(self, prompt):
        return "SCORE: 0.8"


class _CountingMetric(BaseMetric):
    def __init__(self):
        super().__init__(name="counted")
        self.calls = 0

    def score(self, row, backend):
        self.calls += 1
        return 0.5


ROW = {"question": "q", "context": "c", "answer": "a"}


def _seed_nan(cache_path):
    cache = EvaluationCache(cache_path)
    cache.set("counted", "fake", ROW, math.nan)
    cache.close()


def test_poisoned_cache_entry_is_measured_again(tmp_path):
    cache_path = str(tmp_path / "cache.db")
    _seed_nan(cache_path)

    metric = _CountingMetric()
    evaluator = RAGEvaluator(backend=_Backend(), cache_path=cache_path)
    evaluator.add_metric(metric)
    results = evaluator.evaluate([ROW])

    assert results["averages"] == {"counted": 0.5}
    assert results["errors"] == {"counted": 0}
    assert metric.calls == 1


def test_the_remeasured_score_replaces_the_poisoned_one(tmp_path):
    cache_path = str(tmp_path / "cache.db")
    _seed_nan(cache_path)

    first = RAGEvaluator(backend=_Backend(), cache_path=cache_path)
    first.add_metric(_CountingMetric())
    first.evaluate([ROW])

    metric = _CountingMetric()
    second = RAGEvaluator(backend=_Backend(), cache_path=cache_path)
    second.add_metric(metric)
    results = second.evaluate([ROW])

    assert metric.calls == 0  # served from the cache the first run repaired
    assert results["averages"] == {"counted": 0.5}

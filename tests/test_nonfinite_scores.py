"""Non-finite scores must be excluded as errors, never clamped to 1.0.

min(1.0, nan) is 1.0 in Python, so an unguarded clamp turns a broken
judge or NaN embeddings into a perfect average. The contract is the
same as any other scoring failure: per-sample None plus an error count.
"""
import math

import pytest

from rag_eval import RAGEvaluator
from rag_eval.metrics.base import BaseMetric
from rag_eval.metrics.semantic_similarity import (
    BackendCapabilityError,
    SemanticSimilarityMetric,
)


class _Backend:
    model = "fake"

    def generate(self, prompt):
        return "SCORE: 0.8"

    def embed(self, text):
        return [math.nan, 1.0]


class _FixedMetric(BaseMetric):
    def __init__(self, name, value):
        super().__init__(name=name)
        self._value = value

    def score(self, row, backend):
        return self._value


ROWS = [{"question": "q", "context": "c", "answer": "a", "ground_truth": "g"}]


def test_nan_and_inf_scores_are_errors_not_perfect_scores():
    evaluator = RAGEvaluator(backend=_Backend())
    evaluator.add_metric(_FixedMetric("nan_metric", math.nan))
    evaluator.add_metric(_FixedMetric("inf_metric", math.inf))
    evaluator.add_metric(_FixedMetric("good", 0.5))
    results = evaluator.evaluate(ROWS)
    assert results["averages"] == {"good": 0.5}
    assert results["errors"] == {"nan_metric": 1, "inf_metric": 1, "good": 0}
    assert results["per_sample"]["nan_metric"] == [None]


def test_nan_embeddings_are_excluded_not_scored_perfect():
    evaluator = RAGEvaluator(backend=_Backend())
    evaluator.add_metric(SemanticSimilarityMetric())
    results = evaluator.evaluate(ROWS)
    assert "semantic_similarity" not in results["averages"]
    assert results["errors"]["semantic_similarity"] == 1


def test_semantic_similarity_direct_call_rejects_nan_embeddings():
    metric = SemanticSimilarityMetric()
    with pytest.raises(BackendCapabilityError):
        metric.score(ROWS[0], _Backend())

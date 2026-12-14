"""Core RAG evaluation orchestrator."""
import asyncio
import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DEFAULT_CONCURRENCY = 20


def _finite_score(value: Any) -> float:
    """Return value as float, rejecting NaN and infinities.

    An unguarded min(1.0, nan) clamp yields 1.0, so a non-finite score
    must fail loudly here and be counted as a scoring error instead.
    Runs before the cache write so a poisoned score is never persisted.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"metric returned a non-finite score: {value!r}")
    return number


def _call_score(metric: Any, item: dict[str, Any], backend: Any) -> float:
    """Call ``metric.score`` off the event loop's thread.

    asyncio cannot raise StopIteration into a Future: on Python 3.11 and older
    ``Future.set_exception`` raises TypeError, the wrapping future stays pending
    and ``gather`` never returns, so one generator-bodied metric (``next()`` on an
    empty iterator) hung the whole run instead of failing one sample. Converting
    it here turns that into the counted scoring error every other failure gets.
    """
    try:
        return metric.score(item, backend)
    except StopIteration:
        raise RuntimeError("metric.score raised StopIteration") from None


class RAGEvaluator:
    """Orchestrates RAG pipeline evaluation across one or more metrics.

    Args:
        backend: An LLM backend instance used to power LLM-as-judge evaluation.
        cache_path: Optional path for SQLite cache database. Pass None to disable.
        max_concurrency: Max parallel scoring tasks (default 20).
    """

    def __init__(
        self,
        backend: Any,
        cache_path: Optional[str] = None,
        max_concurrency: int = _DEFAULT_CONCURRENCY,
    ) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
            raise TypeError("max_concurrency must be an int")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self.backend = backend
        self.metrics: list[Any] = []
        self._max_concurrency = max_concurrency
        from rag_eval.utils.cache import EvaluationCache
        self.cache = EvaluationCache(db_path=cache_path) if cache_path else None

    def add_metric(self, metric: Any) -> None:
        """Register a metric to be computed during evaluation."""
        self.metrics.append(metric)

    def evaluate(
        self,
        dataset: list[dict[str, Any]],
        on_progress: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Run all registered metrics over the dataset (synchronous).

        Safe to call from regular Python scripts. If already inside an async
        event loop (Jupyter, FastAPI, etc.), use ``await aevaluate()`` instead.

        Args:
            dataset: List of dicts containing ``question``, ``context``, ``answer``.
            on_progress: Optional zero-argument callable invoked after each
                score completes. Use to drive a progress bar.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.aevaluate(dataset, on_progress=on_progress)).result()
        return asyncio.run(self.aevaluate(dataset, on_progress=on_progress))

    async def aevaluate(
        self,
        dataset: list[dict[str, Any]],
        on_progress: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Run all registered metrics asynchronously over the dataset.

        Args:
            dataset: List of dicts containing ``question``, ``context``, ``answer``.
            on_progress: Optional zero-argument callable invoked after each
                score completes. Fires ``len(dataset) * len(metrics)`` times total.

        Returns:
            Dict with ``averages`` (per-metric mean over successfully scored
            samples), ``per_sample`` (per-metric score list, ``None`` where
            scoring failed), and ``errors`` (per-metric count of samples
            excluded from the average because scoring raised).
        """
        if not dataset:
            raise ValueError("Dataset must not be empty.")
        if not self.metrics:
            raise ValueError("No metrics registered.")

        # re-create semaphore inside the running loop
        sem = asyncio.Semaphore(self._max_concurrency)

        per_metric_scores: dict[str, list[Optional[float]]] = {m.name: [] for m in self.metrics}

        async def score_task(metric: Any, item: dict[str, Any]) -> float:
            try:
                model_name = getattr(self.backend, "model", "default")
                if self.cache:
                    cached = self.cache.get(metric.name, model_name, item)
                    if cached is not None:
                        try:
                            return _finite_score(cached)
                        except ValueError:
                            # a poisoned entry (nan/inf) from an older release. Nothing
                            # writes on failure, so failing here would repeat forever:
                            # measure the row again and overwrite the key.
                            logger.warning("dropping non-finite cached score for %s", metric.name)

                async with sem:
                    loop = asyncio.get_running_loop()
                    score = await loop.run_in_executor(None, _call_score, metric, item, self.backend)
                score = _finite_score(score)

                if self.cache:
                    self.cache.set(metric.name, model_name, item, score)
                return score
            finally:
                if on_progress is not None:
                    try:
                        on_progress()
                    except Exception:
                        logger.exception("on_progress callback raised")

        tasks = [
            score_task(metric, item)
            for item in dataset
            for metric in self.metrics
        ]

        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        per_metric_errors: dict[str, int] = {m.name: 0 for m in self.metrics}

        idx = 0
        for _item in dataset:
            for metric in self.metrics:
                res = raw_results[idx]
                if isinstance(res, Exception):
                    logger.error("Error scoring %s: %s: %s", metric.name, type(res).__name__, res)
                    per_metric_scores[metric.name].append(None)
                    per_metric_errors[metric.name] += 1
                else:
                    # score_task returns only what _finite_score approved (a float) or
                    # raises, so there is no non-numeric value left to convert here
                    per_metric_scores[metric.name].append(max(0.0, min(1.0, res)))
                idx += 1

        averages = {}
        for name, scores in per_metric_scores.items():
            valid = [s for s in scores if s is not None]
            if valid:
                averages[name] = round(sum(valid) / len(valid), 4)

        return {"averages": averages, "per_sample": per_metric_scores, "errors": per_metric_errors}

    def generate_report(
        self, results: dict[str, Any], output: str = "eval_report.html"
    ) -> str:
        """Generate an HTML evaluation report.

        Args:
            results: Output from evaluate().
            output: Destination file path for the HTML report.

        Returns:
            Path to the generated report.
        """
        from rag_eval.report.generator import generate_html_report
        generate_html_report(results, output)
        logger.info("Report saved to %s", output)
        return output

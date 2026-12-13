"""List context must reach the judge flattened, not as a Python repr.

README promises list context support. Attribution, precision and recall
already join chunks with the shared separator; these four metrics sent
"['chunk one', 'chunk two']" verbatim in the judge prompt.
"""
import pytest

from rag_eval.metrics.faithfulness import FaithfulnessMetric
from rag_eval.metrics.groundedness import GroundednessMetric
from rag_eval.metrics.hallucination import HallucinationMetric
from rag_eval.metrics.utilization import ContextUtilizationMetric

ROW = {
    "question": "q",
    "context": ["chunk one", "chunk two"],
    "answer": "a",
}


class _RecordingBackend:
    model = "fake"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "SCORE: 0.8"


@pytest.mark.parametrize(
    "metric",
    [
        FaithfulnessMetric(),
        HallucinationMetric(),
        GroundednessMetric(),
        ContextUtilizationMetric(),
    ],
)
def test_list_context_is_flattened_in_judge_prompt(metric):
    backend = _RecordingBackend()
    metric.score(ROW, backend)
    prompt = backend.prompts[0]
    assert "chunk one\n---\nchunk two" in prompt
    assert "['chunk one'" not in prompt

"""LLM-as-a-judge (G-Eval) scoring, with an offline deterministic fallback.

Real path
---------
Uses DeepEval's ``GEval`` metric (https://github.com/confident-ai/deepeval). G-Eval
prompts an LLM to grade the OCR output against the ground truth using a rubric,
returning a 0..1 score plus a natural-language reason. This requires:

    pip install deepeval
    export OPENAI_API_KEY=sk-...            # or configure another DeepEval model
    export OCR_JUDGE_MODEL=gpt-4o-mini      # optional, defaults to gpt-4o-mini

Offline path
------------
When DeepEval or an API key is unavailable (or ``OCR_FORCE_MOCK_JUDGE=1``), a
``MockJudge`` derives a stable pseudo-score from the deterministic text metrics.
It lets the whole pipeline, UI and test-suite run with zero network access while
keeping the same interface as the real judge.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ..config import (
    DEFAULT_CRITERIA,
    ENV_FORCE_MOCK_JUDGE,
    ENV_JUDGE_MODEL,
    ENV_OPENAI_KEY,
    env_flag,
)
from .text_metrics import jaccard_tokens, normalized_similarity


@dataclass
class JudgeResult:
    score: float          # 0..1, higher is better
    reason: str
    backend: str          # "deepeval-geval" | "mock-judge"


class MockJudge:
    """Deterministic stand-in for the LLM judge (offline).

    Blends normalised edit similarity with token-set overlap so that the score
    tracks genuine transcription quality without ever calling a model.
    """

    backend = "mock-judge"

    def __init__(self, criteria: str = DEFAULT_CRITERIA):
        self.criteria = criteria

    def score(self, actual_output: str, expected_output: str) -> JudgeResult:
        sim = normalized_similarity(actual_output, expected_output)
        jac = jaccard_tokens(actual_output, expected_output)
        value = round(0.7 * sim + 0.3 * jac, 4)
        reason = (
            f"[offline judge] edit-similarity={sim:.3f}, token-overlap={jac:.3f}. "
            "Score approximates an LLM rubric grade; install DeepEval + set "
            "OPENAI_API_KEY for a real G-Eval assessment."
        )
        return JudgeResult(score=value, reason=reason, backend=self.backend)


class GEvalJudge:
    """Thin wrapper around ``deepeval.metrics.GEval`` (imported lazily)."""

    backend = "deepeval-geval"

    def __init__(self, model: str, criteria: str = DEFAULT_CRITERIA):
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCaseParams

        self._LLMTestCase = None  # bound in score() to avoid import at module load
        self.criteria = criteria
        self.model = model
        self.metric = GEval(
            name="OCR Correctness",
            criteria=criteria,
            evaluation_params=[
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            model=model,
        )

    def score(self, actual_output: str, expected_output: str) -> JudgeResult:
        from deepeval.test_case import LLMTestCase

        test_case = LLMTestCase(
            input="Transcribe every character of the document faithfully.",
            actual_output=actual_output,
            expected_output=expected_output,
        )
        self.metric.measure(test_case)
        return JudgeResult(
            score=float(self.metric.score or 0.0),
            reason=str(getattr(self.metric, "reason", "") or ""),
            backend=self.backend,
        )


def deepeval_available() -> bool:
    try:
        import deepeval  # noqa: F401
        return True
    except Exception:
        return False


def get_judge(criteria: str = DEFAULT_CRITERIA, force_mock: bool | None = None):
    """Return the best available judge given the environment.

    Falls back to the offline ``MockJudge`` unless DeepEval is installed *and* an
    API key is configured *and* the mock override is not set.
    """
    if force_mock is None:
        force_mock = env_flag(ENV_FORCE_MOCK_JUDGE, default=False)

    has_key = bool(os.environ.get(ENV_OPENAI_KEY))
    if force_mock or not deepeval_available() or not has_key:
        return MockJudge(criteria=criteria)

    model = os.environ.get(ENV_JUDGE_MODEL, "gpt-4o-mini")
    try:
        return GEvalJudge(model=model, criteria=criteria)
    except Exception:
        # Any construction failure (bad install, auth, etc.) -> stay offline.
        return MockJudge(criteria=criteria)

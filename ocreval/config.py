"""Shared dataclasses, constants and environment helpers.

Nothing heavy is imported here so this module is safe to load anywhere.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# Environment variable names (documented in the README / .env.example).
ENV_JUDGE_MODEL = "OCR_JUDGE_MODEL"        # e.g. "gpt-4o-mini"
ENV_OPENAI_KEY = "OPENAI_API_KEY"          # required only for the real LLM judge
ENV_FORCE_MOCK_JUDGE = "OCR_FORCE_MOCK_JUDGE"  # "1" to always use the offline judge


# The G-Eval rubric used by the LLM-as-a-judge metric (DeepEval). It is also the
# basis for the offline mock judge's explanation string.
DEFAULT_CRITERIA = (
    "Determine whether the ACTUAL OUTPUT correctly transcribes the document text "
    "shown in the EXPECTED OUTPUT. Reward faithful character/word accuracy, correct "
    "reading order, and preserved structure (tables, lists, math). Penalise dropped, "
    "hallucinated, or reordered content."
)


@dataclass
class Document:
    """A single page/document to run through the OCR engines.

    Attributes
    ----------
    name:
        Human-friendly identifier shown in reports.
    image_path:
        Path to the page image/PDF. Consumed by the *real* OCR engines.
    ground_truth:
        The correct transcription. Used by the metrics/judge to score outputs.
    source_text:
        Optional "what is actually printed on the page" text. Only the offline
        MockEngine reads this to *simulate* an OCR pass without a model. Real
        engines ignore it. Falls back to ``ground_truth`` when not supplied.
    """

    name: str = "document"
    image_path: Optional[str] = None
    ground_truth: Optional[str] = None
    source_text: Optional[str] = None

    def text_to_read(self) -> str:
        """Text the mock engine pretends to 'see' on the page."""
        return self.source_text or self.ground_truth or ""


@dataclass
class EngineScore:
    """Per-engine result plus every computed metric."""

    engine: str
    text: str = ""
    ok: bool = True
    error: Optional[str] = None
    latency_s: float = 0.0

    # Deterministic, offline text metrics (see ocreval.metrics.text_metrics).
    cer: float = 1.0            # character error rate  (lower is better)
    wer: float = 1.0            # word error rate       (lower is better)
    similarity: float = 0.0     # normalised edit similarity 0..1 (higher better)
    jaccard: float = 0.0        # token set overlap 0..1 (higher better)

    # LLM-as-a-judge (G-Eval) score, 0..1 (higher better), plus its rationale.
    geval_score: float = 0.0
    geval_reason: str = ""
    judge_backend: str = ""     # "deepeval-geval" or "mock-judge"

    # Weighted headline score used to rank the leaderboard.
    composite: float = 0.0

    meta: Dict[str, Any] = field(default_factory=dict)


# Weights for the composite headline score. G-Eval (semantic correctness) is
# weighted most heavily, mirroring an LLM-as-a-judge approach,
# with deterministic similarity as a stabiliser.
COMPOSITE_WEIGHTS = {
    "geval_score": 0.6,
    "similarity": 0.3,
    "jaccard": 0.1,
}


def compute_composite(score: EngineScore) -> float:
    """Blend the individual metrics into a single 0..1 headline number."""
    if not score.ok:
        return 0.0
    total = (
        COMPOSITE_WEIGHTS["geval_score"] * score.geval_score
        + COMPOSITE_WEIGHTS["similarity"] * score.similarity
        + COMPOSITE_WEIGHTS["jaccard"] * score.jaccard
    )
    return round(total, 4)


def env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}

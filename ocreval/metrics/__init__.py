"""Scoring metrics for OCR outputs.

``text_metrics`` is pure-stdlib and always available (the offline scoring path).
``geval`` wraps DeepEval's LLM-as-a-judge G-Eval metric and degrades to a
deterministic mock judge when DeepEval / an API key are not present.
"""
from .text_metrics import cer, wer, levenshtein, normalized_similarity, jaccard_tokens
from .geval import get_judge, JudgeResult

__all__ = [
    "cer",
    "wer",
    "levenshtein",
    "normalized_similarity",
    "jaccard_tokens",
    "get_judge",
    "JudgeResult",
]

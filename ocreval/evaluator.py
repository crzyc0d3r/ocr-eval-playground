"""Orchestration: run engines over a document, score, and rank.

Pipeline per engine
--------------------
1. ``engine.run(document)``          -> RawOutput (text, latency, ok/error)
2. deterministic text metrics        -> CER, WER, similarity, jaccard
3. LLM-as-a-judge (G-Eval) or mock   -> semantic correctness score + reason
4. weighted composite                -> single headline number for ranking
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .config import Document, EngineScore, compute_composite, DEFAULT_CRITERIA
from .engines import OCREngine, resolve_engines
from .metrics.geval import get_judge
from .metrics.text_metrics import cer, wer, jaccard_tokens, normalized_similarity


def score_output(engine_name: str, text: str, ok: bool, error: Optional[str],
                 latency_s: float, ground_truth: str, judge) -> EngineScore:
    """Turn one engine's raw text into a fully-scored row."""
    score = EngineScore(
        engine=engine_name,
        text=text,
        ok=ok,
        error=error,
        latency_s=latency_s,
    )
    if not ok:
        return score

    score.cer = cer(ground_truth, text)
    score.wer = wer(ground_truth, text)
    score.similarity = normalized_similarity(ground_truth, text)
    score.jaccard = jaccard_tokens(ground_truth, text)

    judged = judge.score(actual_output=text, expected_output=ground_truth)
    score.geval_score = round(judged.score, 4)
    score.geval_reason = judged.reason
    score.judge_backend = judged.backend

    score.composite = compute_composite(score)
    return score


def evaluate(
    document: Document,
    engines: Optional[Sequence[OCREngine]] = None,
    judge=None,
    criteria: str = DEFAULT_CRITERIA,
    force_mock_judge: Optional[bool] = None,
) -> List[EngineScore]:
    """Run every engine over ``document`` and return scored, ranked results.

    ``engines`` defaults to installed real engines, falling back to the offline
    mock tiers. ``judge`` defaults to real G-Eval when configured, else the mock.
    """
    if engines is None:
        engines = resolve_engines(prefer_real=True)
    if judge is None:
        judge = get_judge(criteria=criteria, force_mock=force_mock_judge)

    ground_truth = document.ground_truth or ""
    results: List[EngineScore] = []
    for engine in engines:
        raw = engine.run(document)
        results.append(
            score_output(
                engine_name=raw.engine,
                text=raw.text,
                ok=raw.ok,
                error=raw.error,
                latency_s=raw.latency_s,
                ground_truth=ground_truth,
                judge=judge,
            )
        )
    return build_leaderboard(results)


def build_leaderboard(results: List[EngineScore]) -> List[EngineScore]:
    """Sort by composite desc, then similarity desc, then latency asc."""
    return sorted(
        results,
        key=lambda s: (-s.composite, -s.similarity, s.latency_s),
    )

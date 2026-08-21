"""Render scored results as rows / a Markdown leaderboard for CLI and UI."""
from __future__ import annotations

from typing import Dict, List

from .config import EngineScore

COLUMNS = [
    ("rank", "Rank"),
    ("engine", "Engine"),
    ("composite", "Score"),
    ("geval_score", "G-Eval"),
    ("cer", "CER"),
    ("wer", "WER"),
    ("similarity", "Similarity"),
    ("jaccard", "Jaccard"),
    ("latency_s", "Latency (s)"),
    ("status", "Status"),
]


def to_rows(results: List[EngineScore]) -> List[Dict]:
    """Flat, display-ready dicts (also convenient for a pandas DataFrame)."""
    rows = []
    for i, s in enumerate(results, start=1):
        rows.append(
            {
                "rank": i,
                "engine": s.engine,
                "composite": round(s.composite, 4),
                "geval_score": round(s.geval_score, 4),
                "cer": round(s.cer, 4),
                "wer": round(s.wer, 4),
                "similarity": round(s.similarity, 4),
                "jaccard": round(s.jaccard, 4),
                "latency_s": round(s.latency_s, 4),
                "status": "ok" if s.ok else f"error: {s.error}",
            }
        )
    return rows


def to_markdown_table(results: List[EngineScore]) -> str:
    rows = to_rows(results)
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r[key]) for key, _ in COLUMNS) + " |")
    return "\n".join(lines)


def winner(results: List[EngineScore]) -> str:
    ok = [r for r in results if r.ok]
    return ok[0].engine if ok else "(no successful engine)"

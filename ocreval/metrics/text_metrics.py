"""Deterministic, dependency-free text-similarity metrics.

These form the *offline* scoring path: they never call a model or a network, so
they run anywhere and back every unit test. All functions treat empty inputs
defensively and return values in intuitive ranges (error rates >= 0, similarity
scores in ``[0, 1]``).
"""
from __future__ import annotations

import re
from typing import List, Sequence


_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize(text: str) -> str:
    """Collapse whitespace and strip, so cosmetic spacing does not skew scores."""
    return re.sub(r"\s+", " ", (text or "").strip())


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance between two sequences (works on strings or token lists)."""
    a = list(a)
    b = list(b)
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Two-row dynamic-programming table -> O(min(len)) memory.
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current[j] = min(
                previous[j] + 1,        # deletion
                current[j - 1] + 1,     # insertion
                previous[j - 1] + cost, # substitution
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate = edit_distance(chars) / len(reference chars)."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(levenshtein(ref, hyp) / len(ref), 4)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate = edit_distance(words) / len(reference words)."""
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(levenshtein(ref, hyp) / len(ref), 4)


def normalized_similarity(a: str, b: str) -> float:
    """1 - (edit_distance / max_len). 1.0 == identical, 0.0 == totally different."""
    na = normalize(a)
    nb = normalize(b)
    if not na and not nb:
        return 1.0
    denom = max(len(na), len(nb))
    if denom == 0:
        return 1.0
    return round(1.0 - levenshtein(na, nb) / denom, 4)


def jaccard_tokens(a: str, b: str) -> float:
    """Jaccard overlap of the two token *sets* (order-insensitive recall proxy)."""
    sa = set(tokenize(a))
    sb = set(tokenize(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return round(len(sa & sb) / len(sa | sb), 4)

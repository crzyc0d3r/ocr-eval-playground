"""A dependency-free engine that *simulates* OCR for offline development.

The mock does not open the image. It reads ``document.text_to_read()`` and
deterministically degrades it according to a target ``error_rate`` (0.0 = a
perfect transcription, higher = noisier). This lets us exercise the scoring,
ranking, reporting and UI layers - and produce a believable leaderboard - with
no models and no network. Every real run replaces these with genuine engines.
"""
from __future__ import annotations

import random
import string

from ..config import Document
from .base import OCREngine


def _seed_for(text: str, seed: int) -> int:
    # Stable across processes (Python's hash() is salted, so avoid it).
    acc = seed
    for ch in text:
        acc = (acc * 131 + ord(ch)) & 0xFFFFFFFF
    return acc


def degrade(text: str, error_rate: float, seed: int = 0) -> str:
    """Apply deterministic substitution/deletion/insertion noise to ``text``."""
    if error_rate <= 0:
        return text
    rng = random.Random(_seed_for(text, seed))
    out = []
    for ch in text:
        r = rng.random()
        if r < error_rate * 0.45 and ch.isalpha():
            out.append(rng.choice(string.ascii_letters))          # substitution
        elif r < error_rate * 0.65:
            continue                                              # deletion
        elif r < error_rate * 0.78:
            out.append(ch)
            out.append(rng.choice(string.ascii_lowercase))        # insertion
        else:
            out.append(ch)                                        # kept
    return "".join(out)


class MockEngine(OCREngine):
    """Configurable simulated engine. Register several to compare 'quality tiers'."""

    is_mock = True
    project_url = ""

    def __init__(self, name: str, error_rate: float = 0.0, base_latency: float = 0.01, seed: int = 0):
        self.name = name
        self.error_rate = error_rate
        self.base_latency = base_latency
        self.seed = seed

    def available(self) -> bool:
        return True

    def _run(self, document: Document) -> str:
        return degrade(document.text_to_read(), self.error_rate, seed=self.seed)


def default_mock_engines() -> list["MockEngine"]:
    """Three tiers so the offline leaderboard has a clear winner and a clear loser."""
    return [
        MockEngine("mock-accurate", error_rate=0.02, base_latency=0.05, seed=1),
        MockEngine("mock-balanced", error_rate=0.08, base_latency=0.03, seed=2),
        MockEngine("mock-fast", error_rate=0.20, base_latency=0.01, seed=3),
    ]

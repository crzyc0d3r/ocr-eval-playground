"""ocreval - a 100% local playground for comparing open-source OCR models.

The package is deliberately split so that the *core* evaluation machinery
(engines registry, deterministic text metrics, evaluator, reporting) imports
with the Python standard library only. Heavy OCR engines and the LLM-as-a-judge
metric are loaded lazily behind optional imports, so the app and its test-suite
run fully offline with a built-in mock engine.
"""

from .config import Document, EngineScore, DEFAULT_CRITERIA
from .evaluator import evaluate, build_leaderboard

__all__ = [
    "Document",
    "EngineScore",
    "DEFAULT_CRITERIA",
    "evaluate",
    "build_leaderboard",
]

__version__ = "0.1.0"

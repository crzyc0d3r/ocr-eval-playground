"""Engine registry.

The registry maps a stable id -> a zero-arg factory. Real engines are only
*constructed*, never imported at module load, so importing this package never
drags in torch/transformers. Use ``available_engines()`` to filter to what can
actually run, and ``default_mock_engines()`` for the offline demo/leaderboard.
"""
from __future__ import annotations

from typing import Callable, Dict, List

from .base import OCREngine, RawOutput
from .mock import MockEngine, default_mock_engines, degrade

# id -> factory. Importing an adapter module is cheap (guards live inside).
_REAL_FACTORIES: Dict[str, Callable[[], OCREngine]] = {}


def _register_real() -> None:
    from .chandra import ChandraEngine
    from .deepseek_ocr import DeepSeekOCREngine
    from .qwen3_vl import Qwen3VLEngine
    from .dots_ocr import DotsOCREngine
    from .granite_docling import GraniteDoclingEngine

    _REAL_FACTORIES.update(
        {
            "chandra": ChandraEngine,
            "deepseek-ocr": DeepSeekOCREngine,
            "qwen3-vl": Qwen3VLEngine,
            "dots-ocr": DotsOCREngine,
            "granite-docling": GraniteDoclingEngine,
        }
    )


_register_real()

# Ordered list of the real engines this playground compares.
REAL_ENGINE_IDS: List[str] = [
    "chandra",
    "deepseek-ocr",
    "qwen3-vl",
    "dots-ocr",
    "granite-docling",
]


def build_engine(engine_id: str) -> OCREngine:
    """Instantiate a real engine by id (does not check availability)."""
    if engine_id not in _REAL_FACTORIES:
        raise KeyError(f"Unknown engine id: {engine_id!r}. Known: {sorted(_REAL_FACTORIES)}")
    return _REAL_FACTORIES[engine_id]()


def all_real_engines() -> List[OCREngine]:
    return [build_engine(eid) for eid in REAL_ENGINE_IDS]


def available_engines() -> List[OCREngine]:
    """Real engines whose heavy dependencies are importable right now."""
    out = []
    for eid in REAL_ENGINE_IDS:
        eng = build_engine(eid)
        try:
            if eng.available():
                out.append(eng)
        except Exception:
            continue
    return out


def engine_catalog() -> List[dict]:
    """Metadata for every real engine (id, availability, pip deps, link)."""
    rows = []
    for eid in REAL_ENGINE_IDS:
        eng = build_engine(eid)
        try:
            avail = eng.available()
        except Exception:
            avail = False
        rows.append(
            {
                "id": eng.name,
                "available": avail,
                "pip_requires": eng.pip_requires,
                "project_url": eng.project_url,
            }
        )
    return rows


def resolve_engines(prefer_real: bool = True) -> List[OCREngine]:
    """Pick the engine set to run.

    Returns installed real engines when any exist (and ``prefer_real``), else the
    offline mock tiers so the app/tests always have something to compare.
    """
    if prefer_real:
        real = available_engines()
        if real:
            return real
    return default_mock_engines()


__all__ = [
    "OCREngine",
    "RawOutput",
    "MockEngine",
    "degrade",
    "default_mock_engines",
    "REAL_ENGINE_IDS",
    "build_engine",
    "all_real_engines",
    "available_engines",
    "engine_catalog",
    "resolve_engines",
]

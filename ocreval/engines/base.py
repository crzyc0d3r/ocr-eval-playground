"""Engine abstraction shared by every OCR adapter.

Design goals
------------
* The *core* app never imports torch/transformers. Each real engine keeps its
  heavy dependencies inside ``_run``/``available`` behind a try-import.
* ``run`` centralises timing + error handling so a crashing engine degrades to a
  scored-zero row instead of taking the whole comparison down.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from ..config import Document


@dataclass
class RawOutput:
    """What an engine produced before scoring."""

    engine: str
    text: str = ""
    ok: bool = True
    error: str | None = None
    latency_s: float = 0.0
    meta: dict = field(default_factory=dict)


class OCREngine(ABC):
    """Base class for all OCR adapters.

    Subclasses set ``name`` / ``pip_requires`` / ``project_url`` and implement
    ``_run`` (and usually ``available``). Everything else is provided here.
    """

    name: str = "base"
    pip_requires: List[str] = []
    project_url: str = ""
    is_mock: bool = False

    def available(self) -> bool:
        """Whether this engine can actually run in the current environment."""
        return True

    @abstractmethod
    def _run(self, document: Document) -> str:
        """Return the transcribed text for ``document``. May raise."""
        raise NotImplementedError

    def run(self, document: Document) -> RawOutput:
        """Execute the engine, capturing latency and any exception."""
        start = time.perf_counter()
        try:
            text = self._run(document)
            elapsed = time.perf_counter() - start
            return RawOutput(engine=self.name, text=text or "", latency_s=round(elapsed, 4))
        except Exception as exc:  # noqa: BLE001 - surface failure as a scored row
            elapsed = time.perf_counter() - start
            return RawOutput(
                engine=self.name,
                text="",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_s=round(elapsed, 4),
            )

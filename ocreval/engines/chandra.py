"""Adapter for Datalab **Chandra OCR** - a state-of-the-art document OCR model.

Project : https://github.com/datalab-to/chandra
Model   : https://huggingface.co/datalab-to/chandra
Install : pip install "chandra-ocr[hf]"     (HuggingFace/local inference)
          # or run a vLLM server and use method="vllm" (lighter client install)

Chandra converts images/PDFs to structured Markdown/HTML/JSON while preserving
layout. We take its Markdown rendering as the transcription for scoring.
"""
from __future__ import annotations

from ..config import Document
from .base import OCREngine


class ChandraEngine(OCREngine):
    name = "chandra"
    pip_requires = ["chandra-ocr"]
    project_url = "https://github.com/datalab-to/chandra"

    def __init__(self, method: str = "hf"):
        # "hf" = local HuggingFace weights, "vllm" = talk to a vLLM server.
        self.method = method
        self._manager = None

    def available(self) -> bool:
        try:
            import chandra  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._manager is None:
            from chandra.model import InferenceManager
            self._manager = InferenceManager(method=self.method)
        return self._manager

    def _run(self, document: Document) -> str:
        if not document.image_path:
            raise ValueError("ChandraEngine requires document.image_path")
        from PIL import Image
        from chandra.model.schema import BatchInputItem

        manager = self._load()
        image = Image.open(document.image_path).convert("RGB")
        batch = [BatchInputItem(image=image, prompt_type="ocr_layout")]
        result = manager.generate(batch)[0]
        return result.markdown or result.raw or ""

"""Adapter for **Granite Docling** (IBM).

Project : https://github.com/docling-project/docling
Model   : https://huggingface.co/ibm-granite/granite-docling-258M
Install : pip install docling      (or: pip install transformers torch)

Granite Docling is a 258M document VLM that emits DocTags, which Docling converts
to Markdown. We use the high-level Docling converter and export Markdown.
"""
from __future__ import annotations

from ..config import Document
from .base import OCREngine

_MODEL_ID = "ibm-granite/granite-docling-258M"


class GraniteDoclingEngine(OCREngine):
    name = "granite-docling"
    pip_requires = ["docling"]
    project_url = "https://huggingface.co/ibm-granite/granite-docling-258M"

    def __init__(self):
        self._converter = None

    def available(self) -> bool:
        try:
            import docling  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._converter is None:
            from docling.document_converter import DocumentConverter
            self._converter = DocumentConverter()
        return self._converter

    def _run(self, document: Document) -> str:
        if not document.image_path:
            raise ValueError("GraniteDoclingEngine requires document.image_path")
        converter = self._load()
        result = converter.convert(document.image_path)
        return result.document.export_to_markdown()

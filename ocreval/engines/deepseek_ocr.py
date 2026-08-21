"""Adapter for **DeepSeek-OCR**.

Project : https://github.com/deepseek-ai/DeepSeek-OCR
Model   : https://huggingface.co/deepseek-ai/DeepSeek-OCR
Install : pip install torch transformers   (GPU strongly recommended)

DeepSeek-OCR exposes an ``infer`` method on the trust-remote-code model that
takes a prompt and an image file and returns the recognised text.
"""
from __future__ import annotations

from ..config import Document
from .base import OCREngine

_MODEL_ID = "deepseek-ai/DeepSeek-OCR"
_PROMPT = "<image>\nFree OCR. "


class DeepSeekOCREngine(OCREngine):
    name = "deepseek-ocr"
    pip_requires = ["torch", "transformers"]
    project_url = "https://github.com/deepseek-ai/DeepSeek-OCR"

    def __init__(self, model_id: str = _MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._tokenizer = None

    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_id, trust_remote_code=True, use_safetensors=True
            ).eval()
        return self._model, self._tokenizer

    def _run(self, document: Document) -> str:
        if not document.image_path:
            raise ValueError("DeepSeekOCREngine requires document.image_path")
        model, tokenizer = self._load()
        # The model's remote code returns the recognised text as a string.
        return model.infer(
            tokenizer,
            prompt=_PROMPT,
            image_file=document.image_path,
            base_size=1024,
            crop_mode=True,
        )

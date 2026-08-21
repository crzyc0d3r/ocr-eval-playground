"""Adapter for **Qwen3-VL** used as an OCR/transcription model.

Project : https://github.com/QwenLM/Qwen3-VL
Model   : https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
Install : pip install "transformers>=4.57" qwen-vl-utils accelerate torch

Qwen3-VL is a general vision-language model; we prompt it to transcribe the page.
"""
from __future__ import annotations

from ..config import Document
from .base import OCREngine

_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
_PROMPT = "Transcribe all text in this document exactly, preserving reading order."


class Qwen3VLEngine(OCREngine):
    name = "qwen3-vl"
    pip_requires = ["transformers>=4.57", "qwen-vl-utils", "accelerate", "torch"]
    project_url = "https://github.com/QwenLM/Qwen3-VL"

    def __init__(self, model_id: str = _MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._processor = None

    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is None:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype="auto", device_map="auto"
            )
            self._processor = AutoProcessor.from_pretrained(self.model_id)
        return self._model, self._processor

    def _run(self, document: Document) -> str:
        if not document.image_path:
            raise ValueError("Qwen3VLEngine requires document.image_path")
        model, processor = self._load()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": document.image_path},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        generated = model.generate(**inputs, max_new_tokens=4096)
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0]

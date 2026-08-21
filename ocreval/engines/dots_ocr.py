"""Adapter for **dots.ocr** (rednote-hilab).

Project : https://github.com/rednote-hilab/dots.ocr
Model   : https://huggingface.co/rednote-hilab/dots.ocr
Install : pip install torch transformers qwen-vl-utils

dots.ocr is a compact layout+text model; we take its text output for scoring.
"""
from __future__ import annotations

from ..config import Document
from .base import OCREngine

_MODEL_ID = "rednote-hilab/dots.ocr"
_PROMPT = (
    "Extract the text content from this image in natural reading order. "
    "Return plain text only."
)


class DotsOCREngine(OCREngine):
    name = "dots-ocr"
    pip_requires = ["torch", "transformers", "qwen-vl-utils"]
    project_url = "https://github.com/rednote-hilab/dots.ocr"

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
            from transformers import AutoModelForCausalLM, AutoProcessor

            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, trust_remote_code=True, torch_dtype="auto", device_map="auto"
            )
            self._processor = AutoProcessor.from_pretrained(
                self.model_id, trust_remote_code=True
            )
        return self._model, self._processor

    def _run(self, document: Document) -> str:
        if not document.image_path:
            raise ValueError("DotsOCREngine requires document.image_path")
        from PIL import Image

        model, processor = self._load()
        image = Image.open(document.image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=4096)
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0]

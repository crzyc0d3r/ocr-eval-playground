"""Load bundled sample documents (JSON) into ``Document`` objects."""
from __future__ import annotations

import json
import os
from typing import List

from .config import Document

SAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "samples")


def load_document(path: str) -> Document:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return Document(
        name=data.get("name", os.path.splitext(os.path.basename(path))[0]),
        image_path=data.get("image_path"),
        ground_truth=data.get("ground_truth"),
        source_text=data.get("source_text"),
    )


def list_sample_paths(samples_dir: str = SAMPLES_DIR) -> List[str]:
    if not os.path.isdir(samples_dir):
        return []
    return sorted(
        os.path.join(samples_dir, f)
        for f in os.listdir(samples_dir)
        if f.endswith(".json")
    )


def load_all_samples(samples_dir: str = SAMPLES_DIR) -> List[Document]:
    return [load_document(p) for p in list_sample_paths(samples_dir)]

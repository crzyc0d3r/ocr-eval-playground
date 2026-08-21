#!/usr/bin/env python3
"""Headless CLI runner for the OCR evaluation playground.

Runs a document through the available engines (real engines if installed, else
the offline mock tiers), scores them, and prints a Markdown leaderboard. Fully
offline by default.

Examples
--------
    python run_eval.py                                   # bundled invoice, mock judge
    python run_eval.py --doc data/samples/research_note.json
    python run_eval.py --image scan.png --ground-truth truth.txt
    python run_eval.py --list-engines                    # show engine availability
"""
from __future__ import annotations

import argparse
import json
import sys

from ocreval.config import Document
from ocreval.engines import engine_catalog, resolve_engines
from ocreval.evaluator import evaluate
from ocreval.report import to_markdown_table, to_rows, winner
from ocreval.samples import load_document


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare open-source OCR engines locally.")
    parser.add_argument("--doc", help="Path to a sample JSON document.")
    parser.add_argument("--image", help="Path to a page image/PDF for real engines.")
    parser.add_argument("--ground-truth", help="Path to a ground-truth .txt file.")
    parser.add_argument("--source-text", help="Path to source text for the mock engine.")
    parser.add_argument("--mock-judge", action="store_true",
                        help="Force the offline judge even if DeepEval is configured.")
    parser.add_argument("--json", action="store_true", help="Emit JSON rows instead of a table.")
    parser.add_argument("--list-engines", action="store_true",
                        help="Print the engine catalog (availability) and exit.")
    args = parser.parse_args(argv)

    if args.list_engines:
        print(json.dumps(engine_catalog(), indent=2))
        return 0

    if args.doc:
        document = load_document(args.doc)
    else:
        gt = _read_text(args.ground_truth) if args.ground_truth else None
        st = _read_text(args.source_text) if args.source_text else None
        document = Document(
            name="cli-doc",
            image_path=args.image,
            ground_truth=gt,
            source_text=st,
        )
        if document.ground_truth is None and args.doc is None and not args.image:
            document = load_document("data/samples/invoice.json")

    engines = resolve_engines(prefer_real=True)
    engine_ids = ", ".join(e.name for e in engines)
    print(f"# OCR evaluation: {document.name}")
    print(f"Engines: {engine_ids}")

    results = evaluate(document, engines=engines, force_mock_judge=args.mock_judge or None)
    judge_backend = next((r.judge_backend for r in results if r.judge_backend), "n/a")
    print(f"Judge backend: {judge_backend}\n")

    if args.json:
        print(json.dumps(to_rows(results), indent=2))
    else:
        print(to_markdown_table(results))
        print(f"\nWinner: **{winner(results)}**")
    return 0


if __name__ == "__main__":
    sys.exit(main())

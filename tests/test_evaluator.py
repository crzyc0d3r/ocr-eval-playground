from ocreval.config import Document
from ocreval.engines.mock import MockEngine
from ocreval.evaluator import evaluate, build_leaderboard
from ocreval.report import to_rows, to_markdown_table, winner
from ocreval.samples import load_all_samples, load_document, list_sample_paths


def _doc():
    text = "The quick brown fox jumps over the lazy dog. " * 4
    return Document(name="t", ground_truth=text, source_text=text)


def test_accurate_engine_wins():
    doc = _doc()
    engines = [
        MockEngine("accurate", error_rate=0.01, seed=1),
        MockEngine("sloppy", error_rate=0.40, seed=2),
    ]
    results = evaluate(doc, engines=engines, force_mock_judge=True)
    assert results[0].engine == "accurate"
    assert results[0].composite > results[-1].composite
    assert winner(results) == "accurate"


def test_perfect_engine_scores_top():
    doc = _doc()
    engines = [MockEngine("perfect", error_rate=0.0)]
    results = evaluate(doc, engines=engines, force_mock_judge=True)
    r = results[0]
    assert r.cer == 0.0
    assert r.similarity == 1.0
    assert r.geval_score >= 0.99
    assert r.composite >= 0.99


def test_failing_engine_is_scored_not_fatal():
    class Boom(MockEngine):
        def _run(self, document):
            raise RuntimeError("gpu on fire")

    doc = _doc()
    engines = [MockEngine("ok", error_rate=0.02), Boom("boom")]
    results = evaluate(doc, engines=engines, force_mock_judge=True)
    boom = [r for r in results if r.engine == "boom"][0]
    assert boom.ok is False
    assert "gpu on fire" in boom.error
    assert boom.composite == 0.0
    # A failure must never outrank a working engine.
    assert results[0].engine == "ok"


def test_leaderboard_sorted_desc():
    doc = _doc()
    engines = [
        MockEngine("a", error_rate=0.30, seed=1),
        MockEngine("b", error_rate=0.02, seed=2),
        MockEngine("c", error_rate=0.15, seed=3),
    ]
    results = evaluate(doc, engines=engines, force_mock_judge=True)
    composites = [r.composite for r in results]
    assert composites == sorted(composites, reverse=True)


def test_report_helpers():
    doc = _doc()
    results = evaluate(doc, engines=[MockEngine("m", 0.05)], force_mock_judge=True)
    rows = to_rows(results)
    assert rows[0]["rank"] == 1
    assert "Engine" in to_markdown_table(results)


def test_samples_load():
    paths = list_sample_paths()
    assert paths, "expected bundled sample documents"
    docs = load_all_samples()
    assert all(d.ground_truth for d in docs)
    one = load_document(paths[0])
    assert one.name

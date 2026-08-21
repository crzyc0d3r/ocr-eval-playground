from ocreval.config import Document
from ocreval.engines import (
    engine_catalog, build_engine, REAL_ENGINE_IDS, resolve_engines,
    default_mock_engines,
)
from ocreval.engines.mock import MockEngine, degrade


def test_degrade_is_deterministic():
    a = degrade("the quick brown fox jumps", 0.3, seed=7)
    b = degrade("the quick brown fox jumps", 0.3, seed=7)
    assert a == b


def test_degrade_zero_is_identity():
    assert degrade("unchanged text", 0.0) == "unchanged text"


def test_higher_error_rate_diverges_more():
    from ocreval.metrics.text_metrics import cer
    ref = "the quick brown fox jumps over the lazy dog " * 3
    low = cer(ref, degrade(ref, 0.05, seed=1))
    high = cer(ref, degrade(ref, 0.35, seed=1))
    assert high > low


def test_mock_engine_runs_without_image():
    doc = Document(name="d", ground_truth="hello", source_text="hello")
    out = MockEngine("m", error_rate=0.0).run(doc)
    assert out.ok is True
    assert out.text == "hello"
    assert out.engine == "m"


def test_catalog_lists_all_real_engines():
    ids = {row["id"] for row in engine_catalog()}
    assert ids == set(REAL_ENGINE_IDS)
    assert "chandra" in ids


def test_real_engines_unavailable_without_deps():
    # Heavy deps are not installed in the offline test env -> all report False,
    # and crucially importing/instantiating them must not raise.
    for eid in REAL_ENGINE_IDS:
        eng = build_engine(eid)
        assert eng.available() is False
        assert eng.project_url.startswith("http")


def test_resolve_falls_back_to_mocks():
    engines = resolve_engines(prefer_real=True)
    assert engines  # never empty
    assert all(e.is_mock for e in engines)  # no real deps installed here


def test_default_mock_tiers_present():
    names = {e.name for e in default_mock_engines()}
    assert {"mock-accurate", "mock-balanced", "mock-fast"} <= names

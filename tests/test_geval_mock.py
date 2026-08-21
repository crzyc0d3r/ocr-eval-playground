import os

from ocreval.metrics.geval import MockJudge, get_judge, deepeval_available


def test_mock_judge_perfect_match_scores_high():
    j = MockJudge()
    r = j.score("hello world", "hello world")
    assert r.backend == "mock-judge"
    assert r.score >= 0.99


def test_mock_judge_monotonic():
    j = MockJudge()
    good = j.score("the quick brown fox", "the quick brown fox").score
    mid = j.score("the quikc bruwn fox", "the quick brown fox").score
    bad = j.score("zzz", "the quick brown fox").score
    assert good > mid > bad


def test_mock_judge_reason_is_informative():
    r = MockJudge().score("abc", "abd")
    assert "offline judge" in r.reason.lower()


def test_get_judge_defaults_to_mock_offline(monkeypatch):
    # No API key and/or no deepeval -> must return the offline judge.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    judge = get_judge()
    assert judge.__class__.__name__ == "MockJudge"


def test_force_mock_overrides_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-real")
    judge = get_judge(force_mock=True)
    assert judge.__class__.__name__ == "MockJudge"


def test_deepeval_available_returns_bool():
    assert isinstance(deepeval_available(), bool)

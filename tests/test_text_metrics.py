from ocreval.metrics.text_metrics import (
    cer, wer, levenshtein, normalized_similarity, jaccard_tokens, tokenize,
)


def test_levenshtein_basic():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_cer_identical_is_zero():
    assert cer("hello world", "hello world") == 0.0


def test_cer_increases_with_errors():
    clean = cer("hello world", "hello w0rld")
    noisy = cer("hello world", "xxxxx xxxxx")
    assert 0.0 < clean < noisy


def test_wer_word_level():
    assert wer("the quick brown fox", "the quick brown fox") == 0.0
    assert wer("the quick brown fox", "the quick red fox") == 0.25


def test_similarity_bounds():
    assert normalized_similarity("abc", "abc") == 1.0
    assert normalized_similarity("", "") == 1.0
    assert 0.0 <= normalized_similarity("abc", "xyz") <= 1.0


def test_jaccard():
    assert jaccard_tokens("a b c", "a b c") == 1.0
    assert jaccard_tokens("a b c", "d e f") == 0.0
    # intersection {a,b}=2, union {a,b,c,d,x,y}=6 -> 0.3333 (rounded to 4dp)
    assert jaccard_tokens("a b c d", "a b x y") == 0.3333


def test_empty_reference_handling():
    assert cer("", "") == 0.0
    assert cer("", "text") == 1.0


def test_tokenize_lowercases():
    assert tokenize("The Quick, BROWN!") == ["the", "quick", "brown"]

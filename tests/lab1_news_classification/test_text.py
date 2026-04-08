from __future__ import annotations

from lab1_news_classification.text import (
    TextPreprocessingError,
    create_basic_english_tokenizer,
    yield_tokens,
)


def test_yield_tokens_uses_provided_tokenizer() -> None:
    texts = ["Hello World", "Sport news"]

    tokens = list(yield_tokens(texts, tokenizer=lambda text: text.lower().split()))

    assert tokens == [["hello", "world"], ["sport", "news"]]


def test_create_basic_english_tokenizer_returns_callable_or_clear_error() -> None:
    try:
        tokenizer = create_basic_english_tokenizer()
    except TextPreprocessingError as exc:
        assert "torchtext" in str(exc)
    else:
        assert callable(tokenizer)
        assert tokenizer("Hello, WORLD!") == ["hello", ",", "world", "!"]

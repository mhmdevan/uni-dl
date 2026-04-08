"""Tokenization and vocabulary helpers for Lab 1."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence


Tokenizer = Callable[[str], list[str]]


class TextPreprocessingError(RuntimeError):
    """Raised when tokenizer or vocabulary setup cannot be completed."""


def create_basic_english_tokenizer() -> Tokenizer:
    """Create the tokenizer required by the lab instructions."""

    try:
        from torchtext.data.utils import get_tokenizer
    except (ModuleNotFoundError, OSError) as exc:
        raise TextPreprocessingError(
            "torchtext is required to create the tokenizer. Install project dependencies first."
        ) from exc

    return get_tokenizer("basic_english")


def yield_tokens(texts: Iterable[str], tokenizer: Tokenizer) -> Iterator[list[str]]:
    """Yield token lists for vocabulary building."""

    for text in texts:
        yield tokenizer(str(text))


def build_vocabulary(
    data_train: Iterable[str],
    tokenizer: Tokenizer | None = None,
    specials: Sequence[str] = ("<unk>",),
    min_freq: int = 1,
):
    """Build a torchtext vocabulary from training texts only."""

    try:
        from torchtext.vocab import build_vocab_from_iterator
    except (ModuleNotFoundError, OSError) as exc:
        raise TextPreprocessingError(
            "torchtext is required to build the vocabulary. Install project dependencies first."
        ) from exc

    resolved_tokenizer = tokenizer or create_basic_english_tokenizer()
    vocab = build_vocab_from_iterator(
        yield_tokens(data_train, resolved_tokenizer),
        specials=list(specials),
        min_freq=min_freq,
    )

    if "<unk>" in specials:
        vocab.set_default_index(vocab["<unk>"])

    return vocab

"""Data preparation helpers for Lab 3 hyperparameter optimization."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from lab1_news_classification.config import DEFAULT_DATASET_PATH, MIN_FREQ, RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE
from lab1_news_classification.data import NewsDataSplit, encode_labels, load_news_dataset, split_news_dataframe
from lab1_news_classification.dataset import NewsDataset, create_news_dataloader
from lab1_news_classification.text import Tokenizer, build_vocabulary, create_basic_english_tokenizer

VocabularyBuilder = Callable[..., Any]


@dataclass(frozen=True)
class PreparedNewsHpoData:
    """Shared train/validation/test assets reused across Lab 3 trials."""

    data_split: NewsDataSplit
    tokenizer: Tokenizer
    vocab: Any
    train_dataset: NewsDataset
    validation_dataset: NewsDataset
    test_dataset: NewsDataset


@dataclass(frozen=True)
class NewsHpoDataloaders:
    """Trial-ready dataloaders built from a prepared split."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader


def prepare_news_hpo_data(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    *,
    test_size: float = TEST_SIZE,
    validation_size: float = VALIDATION_SIZE,
    random_seed: int = RANDOM_SEED,
    tokenizer: Tokenizer | None = None,
    vocab_builder: VocabularyBuilder = build_vocabulary,
    min_freq: int = MIN_FREQ,
) -> PreparedNewsHpoData:
    """Prepare a fixed split and shared vocabulary for fair HPO trials."""

    dataframe = encode_labels(load_news_dataset(dataset_path))
    data_split = split_news_dataframe(
        dataframe,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_seed,
    )
    resolved_tokenizer = tokenizer or create_basic_english_tokenizer()
    vocab = vocab_builder(
        data_split.train["content"],
        tokenizer=resolved_tokenizer,
        min_freq=min_freq,
    )

    return PreparedNewsHpoData(
        data_split=data_split,
        tokenizer=resolved_tokenizer,
        vocab=vocab,
        train_dataset=NewsDataset(data_split.train, resolved_tokenizer, vocab),
        validation_dataset=NewsDataset(data_split.validation, resolved_tokenizer, vocab),
        test_dataset=NewsDataset(data_split.test, resolved_tokenizer, vocab),
    )


def build_news_hpo_dataloaders(
    prepared_data: PreparedNewsHpoData,
    *,
    batch_size: int,
    shuffle_train: bool = True,
) -> NewsHpoDataloaders:
    """Build dataloaders using a trial-specific batch size."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    return NewsHpoDataloaders(
        train=create_news_dataloader(
            prepared_data.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
        ),
        validation=create_news_dataloader(
            prepared_data.validation_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
        test=create_news_dataloader(
            prepared_data.test_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
    )

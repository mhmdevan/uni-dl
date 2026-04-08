"""Evaluate a saved Lab 1 checkpoint on the deterministic test split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from lab1_news_classification.config import (
    BATCH_SIZE,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from lab1_news_classification.data import encode_labels, load_news_dataset, split_news_dataframe
from lab1_news_classification.dataset import NewsDataset, create_news_dataloader
from lab1_news_classification.model import NewsClassifier, NewsClassifierConfig
from lab1_news_classification.text import create_basic_english_tokenizer
from lab1_news_classification.training import EpochMetrics, evaluate


def evaluate_checkpoint_on_test_set(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    batch_size: int = BATCH_SIZE,
    test_size: float = TEST_SIZE,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_SEED,
    device: str = "cpu",
) -> EpochMetrics:
    """Load the best checkpoint and evaluate it on the test set."""

    checkpoint = load_checkpoint(checkpoint_path)
    dataframe = encode_labels(load_news_dataset(dataset_path))
    data_split = split_news_dataframe(
        dataframe,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_state,
    )

    tokenizer = create_basic_english_tokenizer()
    vocab = checkpoint["vocab"]
    test_dataset = NewsDataset(data_split.test, tokenizer, vocab)
    test_loader = create_news_dataloader(test_dataset, batch_size=batch_size, shuffle=False)

    model = NewsClassifier(NewsClassifierConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])

    return evaluate(model, test_loader, nn.CrossEntropyLoss(), device=device)


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Load a checkpoint and validate the required keys."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_keys = {"model_state_dict", "model_config", "vocab"}
    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        joined_keys = ", ".join(sorted(missing_keys))
        raise ValueError(f"Checkpoint is missing required keys: {joined_keys}")

    return checkpoint

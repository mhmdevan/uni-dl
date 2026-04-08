"""PyTorch Dataset implementation for Lab 1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Protocol

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from lab1_news_classification.config import (
    BATCH_SIZE,
    ENCODED_LABEL_COLUMN,
    TEXT_COLUMN,
    UNKNOWN_TOKEN_ID,
)
from lab1_news_classification.data import DatasetValidationError


class Vocabulary(Protocol):
    """Callable vocabulary interface compatible with torchtext vocab objects."""

    def __call__(self, tokens: Sequence[str]) -> Sequence[int]:
        """Convert tokens to integer ids."""


Tokenizer = Callable[[str], Sequence[str]]


@dataclass(frozen=True)
class NewsBatch:
    """Batch format expected by an EmbeddingBag text classifier."""

    text_ids: torch.Tensor
    offsets: torch.Tensor
    labels: torch.Tensor


class NewsDataset(Dataset):
    """Dataset that converts news text to token ids and returns encoded labels."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: Tokenizer,
        vocab: Vocabulary,
        text_column: str = TEXT_COLUMN,
        label_column: str = ENCODED_LABEL_COLUMN,
        unknown_token_id: int = UNKNOWN_TOKEN_ID,
    ) -> None:
        missing_columns = [
            column for column in (text_column, label_column) if column not in dataframe.columns
        ]
        if missing_columns:
            joined_columns = ", ".join(missing_columns)
            raise DatasetValidationError(f"Dataset is missing required columns: {joined_columns}")

        self._texts = dataframe[text_column].astype(str).reset_index(drop=True)
        self._labels = dataframe[label_column].astype("int64").reset_index(drop=True)
        self._tokenizer = tokenizer
        self._vocab = vocab
        self._unknown_token_id = unknown_token_id

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self._tokenizer(self._texts.iloc[idx])
        token_ids = list(self._vocab(tokens))
        if not token_ids:
            token_ids = [self._unknown_token_id]
        label = self._labels.iloc[idx]

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def collate_embedding_bag_batch(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> NewsBatch:
    """Create concatenated token ids and offsets for ``nn.EmbeddingBag``."""

    if not batch:
        raise ValueError("Cannot collate an empty batch")

    text_tensors, label_tensors = zip(*batch)
    lengths = [len(text_tensor) for text_tensor in text_tensors]
    if any(length == 0 for length in lengths):
        raise ValueError("Cannot collate texts with zero token ids")

    offsets = torch.tensor([0, *accumulate(lengths[:-1])], dtype=torch.long)

    return NewsBatch(
        text_ids=torch.cat(text_tensors),
        offsets=offsets,
        labels=torch.stack(label_tensors),
    )


def create_news_dataloader(
    dataset: NewsDataset,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
) -> DataLoader:
    """Create a DataLoader that returns ``NewsBatch`` instances."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_embedding_bag_batch,
    )

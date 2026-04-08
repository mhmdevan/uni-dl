from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import torch

from lab1_news_classification.data import encode_labels
from lab1_news_classification.dataset import (
    NewsBatch,
    NewsDataset,
    collate_embedding_bag_batch,
    create_news_dataloader,
)


class FakeVocab:
    def __init__(self) -> None:
        self._token_to_id = {
            "<unk>": 0,
            "hello": 1,
            "world": 2,
            "sport": 3,
        }

    def __call__(self, tokens: Sequence[str]) -> list[int]:
        return [self._token_to_id.get(token, self._token_to_id["<unk>"]) for token in tokens]


def test_collate_embedding_bag_batch_creates_text_ids_offsets_and_labels() -> None:
    batch = [
        (torch.tensor([1, 2], dtype=torch.long), torch.tensor(0, dtype=torch.long)),
        (torch.tensor([3], dtype=torch.long), torch.tensor(1, dtype=torch.long)),
    ]

    news_batch = collate_embedding_bag_batch(batch)

    assert torch.equal(news_batch.text_ids, torch.tensor([1, 2, 3], dtype=torch.long))
    assert torch.equal(news_batch.offsets, torch.tensor([0, 2], dtype=torch.long))
    assert torch.equal(news_batch.labels, torch.tensor([0, 1], dtype=torch.long))


def test_create_news_dataloader_returns_news_batch() -> None:
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT", "sport"],
                "content": ["Hello world", "Sport world"],
            }
        )
    )
    dataset = NewsDataset(
        dataframe=dataframe,
        tokenizer=lambda text: text.lower().split(),
        vocab=FakeVocab(),
    )

    dataloader = create_news_dataloader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(dataloader))

    assert isinstance(batch, NewsBatch)
    assert torch.equal(batch.text_ids, torch.tensor([1, 2, 3, 2], dtype=torch.long))
    assert torch.equal(batch.offsets, torch.tensor([0, 2], dtype=torch.long))
    assert torch.equal(batch.labels, torch.tensor([0, 3], dtype=torch.long))


def test_news_dataset_replaces_empty_token_lists_with_unknown_token() -> None:
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT"],
                "content": ["..."],
            }
        )
    )
    dataset = NewsDataset(
        dataframe=dataframe,
        tokenizer=lambda text: [],
        vocab=FakeVocab(),
    )

    text_tensor, _ = dataset[0]

    assert torch.equal(text_tensor, torch.tensor([0], dtype=torch.long))

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import pytest
import torch

from lab1_news_classification.data import DatasetValidationError, encode_labels
from lab1_news_classification.dataset import NewsDataset


class FakeVocab:
    def __init__(self) -> None:
        self._token_to_id = {
            "<unk>": 0,
            "hello": 1,
            "world": 2,
        }

    def __call__(self, tokens: Sequence[str]) -> list[int]:
        return [self._token_to_id.get(token, self._token_to_id["<unk>"]) for token in tokens]


def test_news_dataset_returns_token_id_tensor_and_label_tensor() -> None:
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT"],
                "content": ["Hello unknown WORLD"],
            }
        )
    )

    dataset = NewsDataset(
        dataframe=dataframe,
        tokenizer=lambda text: text.lower().split(),
        vocab=FakeVocab(),
    )

    text_tensor, label_tensor = dataset[0]

    assert torch.equal(text_tensor, torch.tensor([1, 0, 2], dtype=torch.long))
    assert torch.equal(label_tensor, torch.tensor(0, dtype=torch.long))


def test_news_dataset_rejects_missing_encoded_label_column() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["IT"],
            "content": ["Hello world"],
        }
    )

    with pytest.raises(DatasetValidationError, match="label"):
        NewsDataset(
            dataframe=dataframe,
            tokenizer=lambda text: text.lower().split(),
            vocab=FakeVocab(),
        )

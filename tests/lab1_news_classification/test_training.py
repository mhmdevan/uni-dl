from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import pytest
import torch
from torch import nn

from lab1_news_classification.data import encode_labels
from lab1_news_classification.dataset import NewsDataset, create_news_dataloader
from lab1_news_classification.model import NewsClassifier, NewsClassifierConfig
from lab1_news_classification.training import evaluate, set_random_seed, train_one_epoch


class FakeVocab:
    def __init__(self) -> None:
        self._token_to_id = {
            "<unk>": 0,
            "tech": 1,
            "market": 2,
            "police": 3,
            "match": 4,
        }

    def __call__(self, tokens: Sequence[str]) -> list[int]:
        return [self._token_to_id.get(token, self._token_to_id["<unk>"]) for token in tokens]


def create_small_dataloader():
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT", "business", "crime", "sport"],
                "content": ["tech tech", "market market", "police police", "match match"],
            }
        )
    )
    dataset = NewsDataset(
        dataframe=dataframe,
        tokenizer=lambda text: text.lower().split(),
        vocab=FakeVocab(),
    )
    return create_news_dataloader(dataset, batch_size=4, shuffle=False)


def test_train_one_epoch_updates_model_and_returns_metrics() -> None:
    set_random_seed(7)
    model = NewsClassifier(
        NewsClassifierConfig(
            vocab_size=5,
            num_classes=4,
            embedding_dim=8,
            hidden_dim=6,
            dropout=0.0,
        )
    )
    dataloader = create_small_dataloader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    first_weight_before = model.classifier[-1].weight.detach().clone()

    metrics = train_one_epoch(model, dataloader, criterion, optimizer)

    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1
    assert not torch.equal(first_weight_before, model.classifier[-1].weight.detach())


def test_evaluate_returns_metrics_without_training() -> None:
    set_random_seed(7)
    model = NewsClassifier(
        NewsClassifierConfig(
            vocab_size=5,
            num_classes=4,
            embedding_dim=8,
            hidden_dim=6,
            dropout=0.0,
        )
    )
    dataloader = create_small_dataloader()
    criterion = nn.CrossEntropyLoss()

    metrics = evaluate(model, dataloader, criterion)

    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1


def test_evaluate_rejects_empty_dataloader() -> None:
    model = NewsClassifier(NewsClassifierConfig(vocab_size=5, dropout=0.0))
    criterion = nn.CrossEntropyLoss()

    with pytest.raises(ValueError, match="empty dataloader"):
        evaluate(model, [], criterion)

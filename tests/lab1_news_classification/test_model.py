from __future__ import annotations

import pytest
import torch

from lab1_news_classification.model import NewsClassifier, NewsClassifierConfig


def test_news_classifier_returns_logits_for_each_class() -> None:
    model = NewsClassifier(
        NewsClassifierConfig(
            vocab_size=10,
            num_classes=4,
            embedding_dim=8,
            hidden_dim=6,
            dropout=0.0,
        )
    )

    logits = model(
        text_ids=torch.tensor([1, 2, 3, 4, 5], dtype=torch.long),
        offsets=torch.tensor([0, 2], dtype=torch.long),
    )

    assert logits.shape == (2, 4)


def test_news_classifier_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        NewsClassifierConfig(vocab_size=0)

    with pytest.raises(ValueError, match="activation_name"):
        NewsClassifierConfig(vocab_size=5, activation_name="GELU")


def test_news_classifier_uses_requested_activation() -> None:
    model = NewsClassifier(
        NewsClassifierConfig(
            vocab_size=10,
            num_classes=4,
            embedding_dim=8,
            hidden_dim=6,
            dropout=0.0,
            activation_name="ELU",
        )
    )

    assert any(isinstance(layer, torch.nn.ELU) for layer in model.classifier)

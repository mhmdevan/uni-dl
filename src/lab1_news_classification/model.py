"""Neural network model for Lab 1 news classification."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from lab1_news_classification.config import DROPOUT, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES

SUPPORTED_ACTIVATIONS = ("ReLU", "LeakyReLU", "ELU")


def create_activation(name: str) -> nn.Module:
    """Build an activation module from a stable string name."""

    activation_factories: dict[str, type[nn.Module]] = {
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "ELU": nn.ELU,
    }
    try:
        return activation_factories[name]()
    except KeyError as exc:
        supported = ", ".join(SUPPORTED_ACTIVATIONS)
        raise ValueError(f"Unsupported activation_name: {name}. Supported values: {supported}") from exc


@dataclass(frozen=True)
class NewsClassifierConfig:
    """Hyperparameters for the baseline news classifier."""

    vocab_size: int
    num_classes: int = NUM_CLASSES
    embedding_dim: int = EMBEDDING_DIM
    hidden_dim: int = HIDDEN_DIM
    dropout: float = DROPOUT
    activation_name: str = "ReLU"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in the [0, 1) range")
        if self.activation_name not in SUPPORTED_ACTIVATIONS:
            supported = ", ".join(SUPPORTED_ACTIVATIONS)
            raise ValueError(
                f"activation_name must be one of: {supported}"
            )


class NewsClassifier(nn.Module):
    """EmbeddingBag-based classifier for short news texts."""

    def __init__(self, config: NewsClassifierConfig) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            mode="mean",
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.hidden_dim),
            create_activation(config.activation_name),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(self, text_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        embedded_text = self.embedding(text_ids, offsets)
        return self.classifier(embedded_text)

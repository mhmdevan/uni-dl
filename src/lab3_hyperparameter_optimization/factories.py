"""Factory helpers for configurable Lab 3 model trials."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from lab1_news_classification.config import DROPOUT, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES
from lab1_news_classification.model import NewsClassifier, NewsClassifierConfig
from lab3_hyperparameter_optimization.config import SUPPORTED_OPTIMIZERS, TrialHyperparameters


def create_news_model(
    *,
    vocab_size: int,
    trial_hyperparameters: TrialHyperparameters,
    num_classes: int = NUM_CLASSES,
    embedding_dim: int = EMBEDDING_DIM,
    hidden_dim: int = HIDDEN_DIM,
    dropout: float = DROPOUT,
) -> NewsClassifier:
    """Create a Lab 1 news classifier configured for one Lab 3 trial."""

    return NewsClassifier(
        NewsClassifierConfig(
            vocab_size=vocab_size,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation_name=trial_hyperparameters.activation_name,
        )
    )


def create_optimizer(
    optimizer_name: str,
    parameters: Iterable[nn.Parameter],
    *,
    learning_rate: float,
) -> torch.optim.Optimizer:
    """Create a torch optimizer from a stable string name."""

    optimizer_factories: dict[str, type[torch.optim.Optimizer]] = {
        "SGD": torch.optim.SGD,
        "Adam": torch.optim.Adam,
        "RMSprop": torch.optim.RMSprop,
    }
    try:
        optimizer_class = optimizer_factories[optimizer_name]
    except KeyError as exc:
        supported = ", ".join(SUPPORTED_OPTIMIZERS)
        raise ValueError(f"optimizer_name must be one of: {supported}") from exc

    kwargs: dict = {"lr": learning_rate}
    if optimizer_name == "SGD":
        kwargs["momentum"] = 0.9
    return optimizer_class(parameters, **kwargs)

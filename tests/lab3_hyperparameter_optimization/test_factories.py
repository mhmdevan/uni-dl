from __future__ import annotations

import pytest
import torch

from lab3_hyperparameter_optimization.config import TrialHyperparameters
from lab3_hyperparameter_optimization.factories import create_news_model, create_optimizer


def test_create_news_model_applies_trial_activation() -> None:
    trial = TrialHyperparameters(
        learning_rate=0.001,
        optimizer_name="Adam",
        activation_name="ELU",
        batch_size=16,
    )

    model = create_news_model(vocab_size=20, trial_hyperparameters=trial)

    assert any(isinstance(layer, torch.nn.ELU) for layer in model.classifier)


def test_create_optimizer_returns_requested_optimizer() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = create_optimizer("RMSprop", [parameter], learning_rate=0.01)

    assert isinstance(optimizer, torch.optim.RMSprop)


def test_create_optimizer_rejects_unknown_name() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    with pytest.raises(ValueError, match="optimizer_name"):
        create_optimizer("AdamW", [parameter], learning_rate=0.01)

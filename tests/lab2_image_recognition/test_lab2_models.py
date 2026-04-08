from __future__ import annotations

import pytest
import torch

from lab2_image_recognition.models import LinearImageClassifier, LinearImageClassifierConfig


def test_linear_image_classifier_returns_logits_for_all_classes() -> None:
    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=10,
            input_channels=3,
            image_size=244,
            hidden_dim=64,
            dropout=0.0,
        )
    )

    logits = model(torch.randn(4, 3, 244, 244))

    assert logits.shape == (4, 10)


def test_linear_image_classifier_config_rejects_invalid_num_classes() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        LinearImageClassifierConfig(num_classes=1)


def test_linear_image_classifier_config_rejects_invalid_dropout() -> None:
    with pytest.raises(ValueError, match="dropout"):
        LinearImageClassifierConfig(num_classes=10, dropout=1.0)

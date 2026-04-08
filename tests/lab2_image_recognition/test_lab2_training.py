from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lab2_image_recognition.models import (
    LinearImageClassifier,
    LinearImageClassifierConfig,
    ResNetImageClassifier,
    ResNetImageClassifierConfig,
)
from lab2_image_recognition.training import (
    evaluate_model,
    fit_image_classifier,
    set_random_seed,
    train_one_epoch,
)


def create_small_image_dataloader(
    image_size: int = 32,
    num_classes: int = 4,
    batch_size: int = 2,
) -> DataLoader:
    images = torch.randn(4, 3, image_size, image_size)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long) % num_classes
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def test_train_one_epoch_updates_linear_model_and_returns_metrics() -> None:
    set_random_seed(7)
    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=4,
            image_size=32,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    dataloader = create_small_image_dataloader(image_size=32, num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    weights_before = model.network[-1].weight.detach().clone()

    metrics = train_one_epoch(model, dataloader, criterion, optimizer)

    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1
    assert not torch.equal(weights_before, model.network[-1].weight.detach())


def test_evaluate_model_returns_metrics_for_linear_classifier() -> None:
    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=4,
            image_size=32,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    dataloader = create_small_image_dataloader(image_size=32, num_classes=4)
    criterion = nn.CrossEntropyLoss()

    metrics = evaluate_model(model, dataloader, criterion)

    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1


def test_fit_image_classifier_runs_for_multiple_epochs() -> None:
    set_random_seed(7)
    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=4,
            image_size=32,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    train_loader = create_small_image_dataloader(image_size=32, num_classes=4)
    test_loader = create_small_image_dataloader(image_size=32, num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    result = fit_image_classifier(
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer,
        epochs=2,
    )

    assert len(result.train_history) == 2
    assert len(result.test_history) == 2
    assert result.final_train_metrics.loss > 0
    assert 0 <= result.final_test_metrics.accuracy <= 1


def test_resnet_image_classifier_returns_logits_for_all_classes() -> None:
    model = ResNetImageClassifier(
        ResNetImageClassifierConfig(
            num_classes=4,
            architecture="resnet18",
            use_pretrained=False,
        )
    )

    logits = model(torch.randn(2, 3, 64, 64))

    assert logits.shape == (2, 4)


def test_resnet_image_classifier_can_freeze_backbone() -> None:
    model = ResNetImageClassifier(
        ResNetImageClassifierConfig(
            num_classes=4,
            architecture="resnet18",
            use_pretrained=False,
            freeze_backbone=True,
        )
    )

    backbone_parameters = [
        parameter.requires_grad
        for name, parameter in model.backbone.named_parameters()
        if not name.startswith("fc.")
    ]
    head_parameters = [
        parameter.requires_grad
        for name, parameter in model.backbone.named_parameters()
        if name.startswith("fc.")
    ]

    assert backbone_parameters
    assert head_parameters
    assert all(not flag for flag in backbone_parameters)
    assert all(flag for flag in head_parameters)


def test_resnet_config_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="Unsupported ResNet architecture"):
        ResNetImageClassifierConfig(num_classes=4, architecture="resnet34")


def test_evaluate_model_rejects_empty_dataloader() -> None:
    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=4,
            image_size=32,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    criterion = nn.CrossEntropyLoss()

    with pytest.raises(ValueError, match="empty dataloader"):
        evaluate_model(model, [], criterion)

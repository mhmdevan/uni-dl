"""Training and evaluation helpers for Lab 2 image recognition."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

from lab2_image_recognition.config import RANDOM_SEED


@dataclass(frozen=True)
class ImageEpochMetrics:
    """Average loss and accuracy for one epoch."""

    loss: float
    accuracy: float


@dataclass(frozen=True)
class ImageTrainingRunResult:
    """Train/test history for a multi-epoch image-classification run."""

    train_history: tuple[ImageEpochMetrics, ...]
    test_history: tuple[ImageEpochMetrics, ...]

    @property
    def final_train_metrics(self) -> ImageEpochMetrics:
        return self.train_history[-1]

    @property
    def final_test_metrics(self) -> ImageEpochMetrics:
        return self.test_history[-1]


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python and torch random seeds for reproducible experiments."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
) -> ImageEpochMetrics:
    """Run one training epoch for an image classifier."""

    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in dataloader:
        images = images.to(resolved_device)
        labels = labels.to(resolved_device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += count_correct_predictions(logits, labels)
        total_examples += batch_size

    return build_epoch_metrics(total_loss, total_correct, total_examples)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> ImageEpochMetrics:
    """Evaluate an image classifier without updating weights."""

    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in dataloader:
        images = images.to(resolved_device)
        labels = labels.to(resolved_device)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += count_correct_predictions(logits, labels)
        total_examples += batch_size

    return build_epoch_metrics(total_loss, total_correct, total_examples)


def fit_image_classifier(
    model: nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    test_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device | str = "cpu",
) -> ImageTrainingRunResult:
    """Train for multiple epochs and return train/test metric history."""

    if epochs <= 0:
        raise ValueError("epochs must be positive")

    train_history: list[ImageEpochMetrics] = []
    test_history: list[ImageEpochMetrics] = []

    for _ in range(epochs):
        train_history.append(
            train_one_epoch(model, train_loader, criterion, optimizer, device=device)
        )
        test_history.append(evaluate_model(model, test_loader, criterion, device=device))

    return ImageTrainingRunResult(
        train_history=tuple(train_history),
        test_history=tuple(test_history),
    )


def count_correct_predictions(logits: torch.Tensor, labels: torch.Tensor) -> int:
    """Count correct class predictions in one batch."""

    predictions = logits.argmax(dim=1)
    return int((predictions == labels).sum().item())


def build_epoch_metrics(total_loss: float, total_correct: int, total_examples: int) -> ImageEpochMetrics:
    """Build averaged epoch metrics and reject empty dataloaders."""

    if total_examples == 0:
        raise ValueError("Cannot calculate metrics for an empty dataloader")

    return ImageEpochMetrics(
        loss=total_loss / total_examples,
        accuracy=total_correct / total_examples,
    )

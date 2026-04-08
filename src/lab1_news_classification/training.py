"""Training and evaluation loops for Lab 1."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

from lab1_news_classification.config import RANDOM_SEED
from lab1_news_classification.dataset import NewsBatch


@dataclass(frozen=True)
class EpochMetrics:
    """Loss and accuracy computed over one pass of a dataloader."""

    loss: float
    accuracy: float


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Set torch and Python RNG seeds for more reproducible experiments."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[NewsBatch],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
) -> EpochMetrics:
    """Train the model for one epoch and return aggregate metrics."""

    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, resolved_device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.text_ids, batch.offsets)
        loss = criterion(logits, batch.labels)
        loss.backward()
        optimizer.step()

        batch_size = batch.labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += count_correct_predictions(logits, batch.labels)
        total_examples += batch_size

    return build_epoch_metrics(total_loss, total_correct, total_examples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: Iterable[NewsBatch],
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> EpochMetrics:
    """Evaluate the model without updating weights."""

    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, resolved_device)
        logits = model(batch.text_ids, batch.offsets)
        loss = criterion(logits, batch.labels)

        batch_size = batch.labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += count_correct_predictions(logits, batch.labels)
        total_examples += batch_size

    return build_epoch_metrics(total_loss, total_correct, total_examples)


def move_batch_to_device(batch: NewsBatch, device: torch.device) -> NewsBatch:
    """Move a batch to the selected torch device."""

    return NewsBatch(
        text_ids=batch.text_ids.to(device),
        offsets=batch.offsets.to(device),
        labels=batch.labels.to(device),
    )


def count_correct_predictions(logits: torch.Tensor, labels: torch.Tensor) -> int:
    """Count how many predictions match the target labels."""

    predictions = logits.argmax(dim=1)
    return int((predictions == labels).sum().item())


def build_epoch_metrics(total_loss: float, total_correct: int, total_examples: int) -> EpochMetrics:
    """Build average loss and accuracy, rejecting empty dataloaders."""

    if total_examples == 0:
        raise ValueError("Cannot calculate metrics for an empty dataloader")

    return EpochMetrics(
        loss=total_loss / total_examples,
        accuracy=total_correct / total_examples,
    )

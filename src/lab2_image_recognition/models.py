"""Model definitions for Lab 2 image recognition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models

from lab2_image_recognition.config import (
    CROP_SIZE,
    DEFAULT_RESNET_ARCHITECTURE,
    IMAGE_CHANNELS,
    LINEAR_DROPOUT,
    LINEAR_HIDDEN_DIM,
    RESNET_FREEZE_BACKBONE,
    RESNET_USE_PRETRAINED,
    SUPPORTED_RESNET_ARCHITECTURES,
)


@dataclass(frozen=True)
class LinearImageClassifierConfig:
    """Hyperparameters for the baseline linear image classifier."""

    num_classes: int
    input_channels: int = IMAGE_CHANNELS
    image_size: int = CROP_SIZE
    hidden_dim: int = LINEAR_HIDDEN_DIM
    dropout: float = LINEAR_DROPOUT

    @property
    def input_features(self) -> int:
        return self.input_channels * self.image_size * self.image_size

    def __post_init__(self) -> None:
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.input_channels <= 0:
            raise ValueError("input_channels must be positive")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in the [0, 1) range")


class LinearImageClassifier(nn.Module):
    """Baseline fully connected image classifier for Lab 2."""

    def __init__(self, config: LinearImageClassifierConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(config.input_features, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


@dataclass(frozen=True)
class ResNetImageClassifierConfig:
    """Configuration for a ResNet-based Lab 2 classifier."""

    num_classes: int
    architecture: str = DEFAULT_RESNET_ARCHITECTURE
    use_pretrained: bool = RESNET_USE_PRETRAINED
    freeze_backbone: bool = RESNET_FREEZE_BACKBONE

    def __post_init__(self) -> None:
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.architecture not in SUPPORTED_RESNET_ARCHITECTURES:
            supported = ", ".join(SUPPORTED_RESNET_ARCHITECTURES)
            raise ValueError(
                f"Unsupported ResNet architecture '{self.architecture}'. Supported: {supported}"
            )


class ResNetImageClassifier(nn.Module):
    """Configurable ResNet18/ResNet50 classifier for Lab 2."""

    def __init__(self, config: ResNetImageClassifierConfig) -> None:
        super().__init__()
        self.backbone = create_resnet_backbone(config)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


def create_resnet_backbone(config: ResNetImageClassifierConfig) -> nn.Module:
    """Create a ResNet backbone with a task-specific classification head."""

    if config.architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if config.use_pretrained else None
        backbone = models.resnet18(weights=weights)
    elif config.architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if config.use_pretrained else None
        backbone = models.resnet50(weights=weights)
    else:
        supported = ", ".join(SUPPORTED_RESNET_ARCHITECTURES)
        raise ValueError(
            f"Unsupported ResNet architecture '{config.architecture}'. Supported: {supported}"
        )

    if config.freeze_backbone:
        for parameter in backbone.parameters():
            parameter.requires_grad = False

    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, config.num_classes)

    if config.freeze_backbone:
        for parameter in backbone.fc.parameters():
            parameter.requires_grad = True

    return backbone

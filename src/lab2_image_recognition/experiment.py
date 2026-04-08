"""End-to-end experiment orchestration for Lab 2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lab2_image_recognition.config import (
    BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_RESNET_ARCHITECTURE,
    LAB2_LINEAR_CHECKPOINT_PATH,
    LAB2_METRICS_PATH,
    LAB2_PREDICTIONS_PATH,
    LAB2_RESNET_CHECKPOINT_PATH,
    LEARNING_RATE,
    LINEAR_DROPOUT,
    LINEAR_HIDDEN_DIM,
    NUM_EPOCHS,
    NUM_WORKERS,
    RANDOM_SEED,
    RESNET_FREEZE_BACKBONE,
    RESNET_USE_PRETRAINED,
    TEST_SIZE,
    WEIGHT_DECAY,
)
from lab2_image_recognition.data import (
    Lab2DataSplit,
    discover_lab2_dataset,
    split_lab2_dataset,
    summarize_lab2_split,
)
from lab2_image_recognition.dataset import create_datasets_from_split, create_image_dataloader
from lab2_image_recognition.models import (
    LinearImageClassifier,
    LinearImageClassifierConfig,
    ResNetImageClassifier,
    ResNetImageClassifierConfig,
)
from lab2_image_recognition.training import (
    ImageEpochMetrics,
    ImageTrainingRunResult,
    evaluate_model,
    fit_image_classifier,
    set_random_seed,
)
from lab2_image_recognition.transforms import create_image_transform
from lab2_image_recognition.visualization import predict_batch_labels, save_batch_prediction_grid


@dataclass(frozen=True)
class Lab2ExperimentConfig:
    """Runtime configuration for the full Lab 2 experiment."""

    dataset_name: str
    test_size: float = TEST_SIZE
    random_seed: int = RANDOM_SEED
    batch_size: int = BATCH_SIZE
    num_workers: int = NUM_WORKERS
    epochs: int = NUM_EPOCHS
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    linear_hidden_dim: int = LINEAR_HIDDEN_DIM
    linear_dropout: float = LINEAR_DROPOUT
    resnet_architecture: str = DEFAULT_RESNET_ARCHITECTURE
    resnet_use_pretrained: bool = RESNET_USE_PRETRAINED
    resnet_freeze_backbone: bool = RESNET_FREEZE_BACKBONE
    metrics_path: Path = LAB2_METRICS_PATH
    predictions_path: Path = LAB2_PREDICTIONS_PATH
    linear_checkpoint_path: Path = LAB2_LINEAR_CHECKPOINT_PATH
    resnet_checkpoint_path: Path = LAB2_RESNET_CHECKPOINT_PATH
    device: str = DEFAULT_DEVICE


@dataclass(frozen=True)
class Lab2ExperimentResult:
    """Saved artifact locations and final metrics for Lab 2."""

    metrics_path: Path
    predictions_path: Path
    linear_checkpoint_path: Path
    resnet_checkpoint_path: Path
    linear_final_metrics: ImageEpochMetrics
    resnet_final_metrics: ImageEpochMetrics
    best_model_name: str


def run_lab2_experiment(config: Lab2ExperimentConfig) -> Lab2ExperimentResult:
    """Train both Lab 2 models, save artifacts, and generate a prediction demo."""

    set_random_seed(config.random_seed)
    data_split = split_lab2_dataset(
        discover_lab2_dataset(config.dataset_name),
        test_size=config.test_size,
        random_state=config.random_seed,
    )

    transform = create_image_transform()
    train_dataset, test_dataset = create_datasets_from_split(data_split, transform)
    train_loader = create_image_dataloader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    test_loader = create_image_dataloader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    criterion = nn.CrossEntropyLoss()

    linear_model, linear_run = train_linear_model(config, data_split, train_loader, test_loader, criterion)
    resnet_model, resnet_run = train_resnet_model(config, data_split, train_loader, test_loader, criterion)

    save_model_checkpoint(
        checkpoint_path=config.linear_checkpoint_path,
        model=linear_model,
        model_name="linear",
        model_config=LinearImageClassifierConfig(
            num_classes=data_split.num_classes,
            hidden_dim=config.linear_hidden_dim,
            dropout=config.linear_dropout,
        ),
        final_metrics=linear_run.final_test_metrics,
        class_to_id=data_split.class_to_id,
        id_to_class=data_split.id_to_class,
    )
    save_model_checkpoint(
        checkpoint_path=config.resnet_checkpoint_path,
        model=resnet_model,
        model_name=config.resnet_architecture,
        model_config=ResNetImageClassifierConfig(
            num_classes=data_split.num_classes,
            architecture=config.resnet_architecture,
            use_pretrained=config.resnet_use_pretrained,
            freeze_backbone=config.resnet_freeze_backbone,
        ),
        final_metrics=resnet_run.final_test_metrics,
        class_to_id=data_split.class_to_id,
        id_to_class=data_split.id_to_class,
    )

    best_model_name, best_model = choose_best_model(
        linear_model=linear_model,
        linear_metrics=linear_run.final_test_metrics,
        resnet_model=resnet_model,
        resnet_metrics=resnet_run.final_test_metrics,
    )

    test_images, test_labels = next(iter(test_loader))
    _, predicted_labels = predict_batch_labels(
        best_model,
        test_images,
        id_to_class=data_split.id_to_class,
        device=config.device,
    )
    save_batch_prediction_grid(
        images=test_images,
        true_labels=test_labels,
        predicted_labels=predicted_labels,
        output_path=config.predictions_path,
        id_to_class=data_split.id_to_class,
        title=f"Lab 2 Prediction Demo ({best_model_name})",
    )

    metrics_report = build_lab2_metrics_report(
        config=config,
        data_split=data_split,
        linear_run=linear_run,
        resnet_run=resnet_run,
        best_model_name=best_model_name,
    )
    write_json(config.metrics_path, metrics_report)

    return Lab2ExperimentResult(
        metrics_path=config.metrics_path,
        predictions_path=config.predictions_path,
        linear_checkpoint_path=config.linear_checkpoint_path,
        resnet_checkpoint_path=config.resnet_checkpoint_path,
        linear_final_metrics=linear_run.final_test_metrics,
        resnet_final_metrics=resnet_run.final_test_metrics,
        best_model_name=best_model_name,
    )


def train_linear_model(
    config: Lab2ExperimentConfig,
    data_split: Lab2DataSplit,
    train_loader,
    test_loader,
    criterion: nn.Module,
) -> tuple[LinearImageClassifier, ImageTrainingRunResult]:
    """Train the baseline linear image classifier."""

    model = LinearImageClassifier(
        LinearImageClassifierConfig(
            num_classes=data_split.num_classes,
            hidden_dim=config.linear_hidden_dim,
            dropout=config.linear_dropout,
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    run_result = fit_image_classifier(
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer,
        epochs=config.epochs,
        device=config.device,
    )
    return model, run_result


def train_resnet_model(
    config: Lab2ExperimentConfig,
    data_split: Lab2DataSplit,
    train_loader,
    test_loader,
    criterion: nn.Module,
) -> tuple[ResNetImageClassifier, ImageTrainingRunResult]:
    """Train the ResNet image classifier."""

    model = ResNetImageClassifier(
        ResNetImageClassifierConfig(
            num_classes=data_split.num_classes,
            architecture=config.resnet_architecture,
            use_pretrained=config.resnet_use_pretrained,
            freeze_backbone=config.resnet_freeze_backbone,
        )
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    run_result = fit_image_classifier(
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer,
        epochs=config.epochs,
        device=config.device,
    )
    return model, run_result


def choose_best_model(
    linear_model: torch.nn.Module,
    linear_metrics: ImageEpochMetrics,
    resnet_model: torch.nn.Module,
    resnet_metrics: ImageEpochMetrics,
) -> tuple[str, torch.nn.Module]:
    """Select the model with the better final test accuracy."""

    if resnet_metrics.accuracy > linear_metrics.accuracy:
        return "resnet", resnet_model
    return "linear", linear_model


def save_model_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    model_name: str,
    model_config: Any,
    final_metrics: ImageEpochMetrics,
    class_to_id: dict[str, int],
    id_to_class: dict[int, str],
) -> None:
    """Save one trained Lab 2 model checkpoint."""

    ensure_parent_directory(checkpoint_path)
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "final_metrics": asdict(final_metrics),
            "class_to_id": class_to_id,
            "id_to_class": id_to_class,
        },
        checkpoint_path,
    )


def build_lab2_metrics_report(
    config: Lab2ExperimentConfig,
    data_split: Lab2DataSplit,
    linear_run: ImageTrainingRunResult,
    resnet_run: ImageTrainingRunResult,
    best_model_name: str,
) -> dict[str, Any]:
    """Build the final JSON report for Lab 2."""

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": config.dataset_name,
        "split": summarize_lab2_split(data_split),
        "training": {
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "device": config.device,
        },
        "linear_model": {
            "config": {
                "hidden_dim": config.linear_hidden_dim,
                "dropout": config.linear_dropout,
            },
            "train_history": [asdict(metrics) for metrics in linear_run.train_history],
            "test_history": [asdict(metrics) for metrics in linear_run.test_history],
            "final_train_metrics": asdict(linear_run.final_train_metrics),
            "final_test_metrics": asdict(linear_run.final_test_metrics),
            "checkpoint_path": str(config.linear_checkpoint_path),
        },
        "resnet_model": {
            "config": {
                "architecture": config.resnet_architecture,
                "use_pretrained": config.resnet_use_pretrained,
                "freeze_backbone": config.resnet_freeze_backbone,
            },
            "train_history": [asdict(metrics) for metrics in resnet_run.train_history],
            "test_history": [asdict(metrics) for metrics in resnet_run.test_history],
            "final_train_metrics": asdict(resnet_run.final_train_metrics),
            "final_test_metrics": asdict(resnet_run.final_test_metrics),
            "checkpoint_path": str(config.resnet_checkpoint_path),
        },
        "artifacts": {
            "metrics_path": str(config.metrics_path),
            "predictions_path": str(config.predictions_path),
        },
        "best_model_name": best_model_name,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON report with stable formatting."""

    ensure_parent_directory(path)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def ensure_parent_directory(path: Path) -> None:
    """Create the output directory for a file path."""

    path.parent.mkdir(parents=True, exist_ok=True)

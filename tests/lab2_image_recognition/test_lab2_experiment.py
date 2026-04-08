from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lab2_image_recognition.config import MNIST_PNG, get_lab2_dataset_config
from lab2_image_recognition.data import ImageSample, Lab2DataSplit
from lab2_image_recognition.experiment import (
    Lab2ExperimentConfig,
    build_lab2_metrics_report,
    choose_best_model,
    save_model_checkpoint,
    write_json,
)
from lab2_image_recognition.models import LinearImageClassifierConfig, ResNetImageClassifierConfig
from lab2_image_recognition.training import ImageEpochMetrics, ImageTrainingRunResult


def create_training_run_result() -> ImageTrainingRunResult:
    metrics = ImageEpochMetrics(loss=0.5, accuracy=0.75)
    return ImageTrainingRunResult(
        train_history=(metrics,),
        test_history=(metrics,),
    )


def test_choose_best_model_prefers_higher_accuracy_model() -> None:
    linear_model = torch.nn.Linear(2, 2)
    resnet_model = torch.nn.Linear(2, 2)

    name, model = choose_best_model(
        linear_model=linear_model,
        linear_metrics=ImageEpochMetrics(loss=0.5, accuracy=0.7),
        resnet_model=resnet_model,
        resnet_metrics=ImageEpochMetrics(loss=0.4, accuracy=0.8),
    )

    assert name == "resnet"
    assert model is resnet_model


def test_save_model_checkpoint_writes_expected_keys(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "models" / "linear.pt"
    model = torch.nn.Linear(4, 2)

    save_model_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        model_name="linear",
        model_config=LinearImageClassifierConfig(num_classes=2, image_size=4, hidden_dim=8, dropout=0.0),
        final_metrics=ImageEpochMetrics(loss=0.2, accuracy=0.9),
        class_to_id={"0": 0, "1": 1},
        id_to_class={0: "0", 1: "1"},
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert checkpoint["model_name"] == "linear"
    assert "model_state_dict" in checkpoint
    assert checkpoint["final_metrics"] == {"loss": 0.2, "accuracy": 0.9}
    assert checkpoint["class_to_id"] == {"0": 0, "1": 1}


def test_build_lab2_metrics_report_serializes_model_sections() -> None:
    class DummyConfig:
        dataset_name = "mnist_png"
        epochs = 1
        batch_size = 2
        learning_rate = 0.001
        weight_decay = 0.0001
        device = "cpu"
        linear_hidden_dim = 32
        linear_dropout = 0.0
        resnet_architecture = "resnet18"
        resnet_use_pretrained = False
        resnet_freeze_backbone = False
        linear_checkpoint_path = Path("models/linear.pt")
        resnet_checkpoint_path = Path("models/resnet.pt")
        metrics_path = Path("reports/metrics.json")
        predictions_path = Path("reports/predictions.png")

    dummy_split = Lab2DataSplit(
        config=get_lab2_dataset_config(MNIST_PNG, data_dir=Path("data")),
        train_samples=(ImageSample(Path("train/0.png"), 0, "0"),),
        test_samples=(ImageSample(Path("test/1.png"), 1, "1"),),
        class_to_id={"0": 0, "1": 1},
        id_to_class={0: "0", 1: "1"},
        used_predefined_test_split=True,
    )

    report = build_lab2_metrics_report(
        config=DummyConfig(),
        data_split=dummy_split,
        linear_run=create_training_run_result(),
        resnet_run=create_training_run_result(),
        best_model_name="linear",
    )

    assert report["dataset_name"] == "mnist_png"
    assert report["training"]["epochs"] == 1
    assert report["linear_model"]["config"] == {"hidden_dim": 32, "dropout": 0.0}
    assert report["resnet_model"]["config"]["architecture"] == "resnet18"
    assert report["best_model_name"] == "linear"


def test_write_json_persists_stable_json_file(tmp_path: Path) -> None:
    output_path = tmp_path / "reports" / "metrics.json"

    write_json(output_path, {"b": 1, "a": 2})

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload == {"a": 2, "b": 1}

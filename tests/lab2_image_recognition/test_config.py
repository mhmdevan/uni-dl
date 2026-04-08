from __future__ import annotations

from pathlib import Path

import pytest

from lab2_image_recognition.config import (
    MASHTOTS_DATASET_V2,
    MNIST_PNG,
    get_lab2_dataset_config,
)


def test_get_lab2_dataset_config_supports_mnist_png(tmp_path: Path) -> None:
    config = get_lab2_dataset_config(MNIST_PNG, data_dir=tmp_path)

    assert config.name == MNIST_PNG
    assert config.root_dir == tmp_path / MNIST_PNG
    assert config.labeled_train_dir == tmp_path / MNIST_PNG / "training"
    assert config.labeled_test_dir == tmp_path / MNIST_PNG / "testing"
    assert config.task_type == "digit classification"
    assert "odd" in config.variant_rule


def test_get_lab2_dataset_config_supports_mashtots_dataset(tmp_path: Path) -> None:
    config = get_lab2_dataset_config(MASHTOTS_DATASET_V2, data_dir=tmp_path)

    assert config.name == MASHTOTS_DATASET_V2
    assert config.root_dir == tmp_path / MASHTOTS_DATASET_V2
    assert config.labeled_train_dir == tmp_path / MASHTOTS_DATASET_V2 / "Train" / "Train"
    assert config.labeled_test_dir is None
    assert config.unlabeled_test_csv == tmp_path / MASHTOTS_DATASET_V2 / "new_test" / "new_test.csv"
    assert config.task_type == "letter classification"
    assert "even" in config.variant_rule


def test_get_lab2_dataset_config_rejects_unknown_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        get_lab2_dataset_config("unknown", data_dir=tmp_path)

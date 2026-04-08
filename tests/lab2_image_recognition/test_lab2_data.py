from __future__ import annotations

from pathlib import Path

import pytest

from lab2_image_recognition.config import MASHTOTS_DATASET_V2, MNIST_PNG
from lab2_image_recognition.data import (
    Lab2DatasetError,
    create_label_mappings,
    discover_available_lab2_datasets,
    discover_lab2_dataset,
    discover_labeled_image_samples,
    split_lab2_dataset,
    summarize_discovered_dataset,
    summarize_lab2_split,
)


def touch_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake image bytes")
    return path


def create_mnist_fixture(data_dir: Path) -> None:
    for split in ("training", "testing"):
        for label in ("0", "1"):
            touch_image(data_dir / MNIST_PNG / split / label / "2.png")
            touch_image(data_dir / MNIST_PNG / split / label / "10.png")


def create_mashtots_fixture(data_dir: Path) -> None:
    for label in ("0", "12"):
        touch_image(data_dir / MASHTOTS_DATASET_V2 / "Train" / "Train" / label / "1.png")
        touch_image(data_dir / MASHTOTS_DATASET_V2 / "Train" / "Train" / label / "2.png")
    new_test_dir = data_dir / MASHTOTS_DATASET_V2 / "new_test"
    new_test_dir.mkdir(parents=True, exist_ok=True)
    (new_test_dir / "new_test.csv").write_text("0,1\n2,3\n", encoding="utf-8")


def test_discover_available_lab2_datasets_reports_present_roots(tmp_path: Path) -> None:
    (tmp_path / MNIST_PNG).mkdir()

    assert discover_available_lab2_datasets(tmp_path) == {
        MNIST_PNG: True,
        MASHTOTS_DATASET_V2: False,
    }


def test_create_label_mappings_uses_stable_natural_order() -> None:
    class_to_id, id_to_class = create_label_mappings(["10", "2", "1"])

    assert class_to_id == {"1": 0, "2": 1, "10": 2}
    assert id_to_class == {0: "1", 1: "2", 2: "10"}


def test_discover_lab2_dataset_reads_mnist_train_and_test_splits(tmp_path: Path) -> None:
    create_mnist_fixture(tmp_path)

    dataset = discover_lab2_dataset(MNIST_PNG, data_dir=tmp_path)
    summary = summarize_discovered_dataset(dataset)

    assert dataset.num_classes == 2
    assert dataset.class_to_id == {"0": 0, "1": 1}
    assert len(dataset.train_samples) == 4
    assert len(dataset.test_samples) == 4
    assert dataset.has_predefined_test_split is True
    assert [sample.path.name for sample in dataset.train_samples[:2]] == ["2.png", "10.png"]
    assert summary["train_class_distribution"] == {"0": 2, "1": 2}
    assert summary["test_class_distribution"] == {"0": 2, "1": 2}


def test_split_lab2_dataset_keeps_predefined_mnist_test_split(tmp_path: Path) -> None:
    create_mnist_fixture(tmp_path)

    dataset = discover_lab2_dataset(MNIST_PNG, data_dir=tmp_path)
    data_split = split_lab2_dataset(dataset, test_size=0.5)
    summary = summarize_lab2_split(data_split)

    assert data_split.used_predefined_test_split is True
    assert len(data_split.train_samples) == 4
    assert len(data_split.test_samples) == 4
    assert summary["train_class_distribution"] == {"0": 2, "1": 2}
    assert summary["test_class_distribution"] == {"0": 2, "1": 2}


def test_discover_lab2_dataset_reads_mashtots_labeled_train_without_predefined_test(
    tmp_path: Path,
) -> None:
    create_mashtots_fixture(tmp_path)

    dataset = discover_lab2_dataset(MASHTOTS_DATASET_V2, data_dir=tmp_path)
    summary = summarize_discovered_dataset(dataset)

    assert dataset.num_classes == 2
    assert dataset.class_to_id == {"0": 0, "12": 1}
    assert len(dataset.train_samples) == 4
    assert len(dataset.test_samples) == 0
    assert dataset.has_predefined_test_split is False
    assert summary["task_type"] == "letter classification"
    assert summary["train_class_distribution"] == {"0": 2, "12": 2}


def test_split_lab2_dataset_creates_stratified_split_for_mashtots(tmp_path: Path) -> None:
    create_mashtots_fixture(tmp_path)

    dataset = discover_lab2_dataset(MASHTOTS_DATASET_V2, data_dir=tmp_path)
    data_split = split_lab2_dataset(dataset, test_size=0.5, random_state=7)
    summary = summarize_lab2_split(data_split)

    assert data_split.used_predefined_test_split is False
    assert len(data_split.train_samples) == 2
    assert len(data_split.test_samples) == 2
    assert summary["train_class_distribution"] == {"0": 1, "12": 1}
    assert summary["test_class_distribution"] == {"0": 1, "12": 1}


def test_discover_labeled_image_samples_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(Lab2DatasetError, match="does not exist"):
        discover_labeled_image_samples(tmp_path / "missing")


def test_discover_labeled_image_samples_rejects_unknown_test_class(tmp_path: Path) -> None:
    touch_image(tmp_path / "2" / "1.png")

    with pytest.raises(Lab2DatasetError, match="Unknown class"):
        discover_labeled_image_samples(tmp_path, class_to_id={"1": 0})


def test_split_lab2_dataset_rejects_invalid_test_size(tmp_path: Path) -> None:
    create_mnist_fixture(tmp_path)

    dataset = discover_lab2_dataset(MNIST_PNG, data_dir=tmp_path)

    with pytest.raises(Lab2DatasetError, match="between 0 and 1"):
        split_lab2_dataset(dataset, test_size=1.0)

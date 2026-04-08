from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lab2_image_recognition.config import MNIST_PNG, get_lab2_dataset_config
from lab2_image_recognition.data import ImageSample, Lab2DataSplit
from lab2_image_recognition.dataset import (
    LR2Dataset,
    create_datasets_from_split,
    create_image_dataloader,
    read_image,
)
from lab2_image_recognition.transforms import create_image_transform


def save_grayscale_png(path: Path, value: int = 255) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.full((28, 28), value, dtype=np.uint8), mode="L")
    image.save(path)
    return path


def test_read_image_reads_png_file_with_pillow_fallback(tmp_path: Path) -> None:
    image_path = save_grayscale_png(tmp_path / "digit.png", value=128)

    image = read_image(image_path)

    assert isinstance(image, np.ndarray)
    assert image.shape == (28, 28)
    assert image.dtype == np.uint8


def test_lr2_dataset_returns_transformed_tensor_and_label_tensor(tmp_path: Path) -> None:
    image_path = save_grayscale_png(tmp_path / "0" / "sample.png")
    dataset = LR2Dataset(
        samples=(ImageSample(path=image_path, label_id=3, label_name="3"),),
        transform=create_image_transform(),
    )

    image_tensor, label_tensor = dataset[0]

    assert image_tensor.shape == (3, 244, 244)
    assert image_tensor.dtype == torch.float32
    assert torch.equal(label_tensor, torch.tensor(3, dtype=torch.long))


def test_create_datasets_from_split_builds_train_and_test_datasets(tmp_path: Path) -> None:
    train_image = save_grayscale_png(tmp_path / "train" / "a.png")
    test_image = save_grayscale_png(tmp_path / "test" / "b.png")
    data_split = Lab2DataSplit(
        config=get_lab2_dataset_config(MNIST_PNG, data_dir=tmp_path),
        train_samples=(ImageSample(train_image, 0, "0"),),
        test_samples=(ImageSample(test_image, 1, "1"),),
        class_to_id={"0": 0, "1": 1},
        id_to_class={0: "0", 1: "1"},
        used_predefined_test_split=False,
    )

    train_dataset, test_dataset = create_datasets_from_split(
        data_split,
        transform=create_image_transform(),
    )

    assert len(train_dataset) == 1
    assert len(test_dataset) == 1


def test_create_image_dataloader_returns_image_batch_and_labels(tmp_path: Path) -> None:
    samples = (
        ImageSample(save_grayscale_png(tmp_path / "0" / "a.png", value=0), 0, "0"),
        ImageSample(save_grayscale_png(tmp_path / "1" / "b.png", value=255), 1, "1"),
    )
    dataset = LR2Dataset(samples=samples, transform=create_image_transform())

    dataloader = create_image_dataloader(dataset, batch_size=2, shuffle=False)
    images, labels = next(iter(dataloader))

    assert images.shape == (2, 3, 244, 244)
    assert images.dtype == torch.float32
    assert torch.equal(labels, torch.tensor([0, 1], dtype=torch.long))

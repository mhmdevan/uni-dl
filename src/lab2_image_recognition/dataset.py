"""PyTorch dataset and dataloader helpers for Lab 2."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from lab2_image_recognition.config import BATCH_SIZE, NUM_WORKERS
from lab2_image_recognition.data import ImageSample, Lab2DataSplit


class ImageTransform(Protocol):
    """Callable image transform interface."""

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Transform an image array into a tensor."""


class ImageReader(Protocol):
    """Callable image reader interface."""

    def __call__(self, image_path: Path) -> np.ndarray:
        """Read an image file from disk."""


def read_image(image_path: Path) -> np.ndarray:
    """Read an image from disk, preferring skimage and falling back to Pillow."""

    try:
        from skimage import io
    except ModuleNotFoundError:
        with Image.open(image_path) as image:
            return np.asarray(image)

    return io.imread(image_path)


class LR2Dataset(Dataset):
    """Image classification dataset for Lab 2."""

    def __init__(
        self,
        samples: Sequence[ImageSample],
        transform: ImageTransform,
        image_reader: ImageReader = read_image,
    ) -> None:
        if transform is None:
            raise ValueError("transform must not be None")

        self._samples = tuple(samples)
        self._transform = transform
        self._image_reader = image_reader

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self._samples[idx]
        image = self._image_reader(sample.path)
        transformed_image = self._transform(image)

        return transformed_image, torch.tensor(sample.label_id, dtype=torch.long)


def create_datasets_from_split(
    data_split: Lab2DataSplit,
    transform: ImageTransform,
    image_reader: ImageReader = read_image,
) -> tuple[LR2Dataset, LR2Dataset]:
    """Create train and test datasets from a discovered split."""

    train_dataset = LR2Dataset(
        samples=data_split.train_samples,
        transform=transform,
        image_reader=image_reader,
    )
    test_dataset = LR2Dataset(
        samples=data_split.test_samples,
        transform=transform,
        image_reader=image_reader,
    )
    return train_dataset, test_dataset


def create_image_dataloader(
    dataset: LR2Dataset,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """Create a default image classification dataloader."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

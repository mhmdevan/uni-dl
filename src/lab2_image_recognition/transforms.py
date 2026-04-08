"""Image transform utilities for Lab 2."""

from __future__ import annotations

import torch
from torchvision import transforms

from lab2_image_recognition.config import CROP_SIZE, IMAGENET_MEAN, IMAGENET_STD, RESIZE_SIZE


def ensure_three_channels(image_tensor: torch.Tensor) -> torch.Tensor:
    """Convert grayscale tensors to 3 channels and drop alpha when needed."""

    if image_tensor.ndim != 3:
        raise ValueError("Expected image tensor with shape [C, H, W]")

    channels = image_tensor.size(0)
    if channels == 1:
        return image_tensor.repeat(3, 1, 1)
    if channels == 3:
        return image_tensor
    if channels == 4:
        return image_tensor[:3]

    raise ValueError(f"Unsupported number of image channels: {channels}")


def create_image_transform(
    resize_size: int = RESIZE_SIZE,
    crop_size: int = CROP_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Create the image preprocessing pipeline described in the lab notebook."""

    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize(resize_size),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Lambda(ensure_three_channels),
            transforms.Normalize(mean, std),
        ]
    )

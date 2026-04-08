from __future__ import annotations

import numpy as np
import pytest
import torch

from lab2_image_recognition.transforms import create_image_transform, ensure_three_channels


def test_ensure_three_channels_repeats_grayscale_tensor() -> None:
    image_tensor = torch.ones((1, 5, 7), dtype=torch.float32)

    output = ensure_three_channels(image_tensor)

    assert output.shape == (3, 5, 7)
    assert torch.equal(output[0], output[1])
    assert torch.equal(output[1], output[2])


def test_ensure_three_channels_keeps_rgb_tensor() -> None:
    image_tensor = torch.ones((3, 5, 7), dtype=torch.float32)

    output = ensure_three_channels(image_tensor)

    assert output.shape == (3, 5, 7)
    assert torch.equal(output, image_tensor)


def test_ensure_three_channels_rejects_unsupported_channels() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        ensure_three_channels(torch.ones((2, 5, 7), dtype=torch.float32))


def test_create_image_transform_converts_grayscale_numpy_to_normalized_rgb_tensor() -> None:
    transform = create_image_transform()
    grayscale_image = np.full((28, 28), 255, dtype=np.uint8)

    output = transform(grayscale_image)

    assert output.shape == (3, 244, 244)
    assert output.dtype == torch.float32


def test_create_image_transform_converts_rgb_numpy_to_tensor() -> None:
    transform = create_image_transform()
    rgb_image = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb_image[..., 1] = 255

    output = transform(rgb_image)

    assert output.shape == (3, 244, 244)
    assert output.dtype == torch.float32

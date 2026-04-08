from __future__ import annotations

from pathlib import Path

import torch

from lab2_image_recognition.visualization import (
    denormalize_image_tensor,
    predict_batch_labels,
    save_batch_prediction_grid,
)


class FixedPredictionModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.size(0)
        logits = torch.zeros(batch_size, 3, dtype=images.dtype, device=images.device)
        logits[:, 1] = 1.0
        return logits


def test_denormalize_image_tensor_returns_clamped_display_tensor() -> None:
    image = torch.zeros((3, 4, 4), dtype=torch.float32)

    output = denormalize_image_tensor(image)

    assert output.shape == (3, 4, 4)
    assert torch.all(output >= 0)
    assert torch.all(output <= 1)


def test_predict_batch_labels_returns_ids_and_labels() -> None:
    model = FixedPredictionModel()
    images = torch.randn(2, 3, 10, 10)

    predicted_ids, predicted_labels = predict_batch_labels(
        model,
        images,
        id_to_class={0: "A", 1: "B", 2: "C"},
    )

    assert predicted_ids == [1, 1]
    assert predicted_labels == ["B", "B"]


def test_save_batch_prediction_grid_writes_png_file(tmp_path: Path) -> None:
    images = torch.randn(2, 3, 244, 244)
    output_path = tmp_path / "reports" / "predictions.png"

    saved_path = save_batch_prediction_grid(
        images=images,
        true_labels=torch.tensor([0, 1], dtype=torch.long),
        predicted_labels=["0", "1"],
        output_path=output_path,
        id_to_class={0: "0", 1: "1"},
        max_images=2,
    )

    assert saved_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0

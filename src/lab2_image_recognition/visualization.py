"""Visualization helpers for Lab 2 prediction demos."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from lab2_image_recognition.config import IMAGENET_MEAN, IMAGENET_STD, VISUALIZATION_MAX_IMAGES


def denormalize_image_tensor(
    image_tensor: torch.Tensor,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Reverse normalization for display."""

    if image_tensor.ndim != 3:
        raise ValueError("Expected image tensor with shape [C, H, W]")

    mean_tensor = torch.tensor(mean, dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    return (image_tensor * std_tensor + mean_tensor).clamp(0.0, 1.0)


def predict_batch_labels(
    model: torch.nn.Module,
    images: torch.Tensor,
    id_to_class: Mapping[int, str] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[list[int], list[str]]:
    """Predict class ids and display labels for a batch of images."""

    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.eval()

    with torch.no_grad():
        logits = model(images.to(resolved_device))
        predicted_ids = logits.argmax(dim=1).cpu().tolist()

    predicted_labels = [
        id_to_class[predicted_id] if id_to_class is not None else str(predicted_id)
        for predicted_id in predicted_ids
    ]
    return predicted_ids, predicted_labels


def save_batch_prediction_grid(
    images: torch.Tensor,
    true_labels: torch.Tensor | Sequence[int],
    predicted_labels: Sequence[str],
    output_path: Path,
    id_to_class: Mapping[int, str] | None = None,
    max_images: int = VISUALIZATION_MAX_IMAGES,
    title: str = "Lab 2 Prediction Demo",
) -> Path:
    """Save a grid of images with true and predicted labels."""

    ensure_parent_directory(output_path)

    if isinstance(true_labels, torch.Tensor):
        true_label_ids = true_labels.cpu().tolist()
    else:
        true_label_ids = list(true_labels)

    num_images = min(len(images), len(predicted_labels), len(true_label_ids), max_images)
    if num_images == 0:
        raise ValueError("Cannot visualize an empty batch")

    figure, axes = plt.subplots(1, num_images, figsize=(4 * num_images, 4))
    if num_images == 1:
        axes = [axes]

    figure.suptitle(title)

    for index in range(num_images):
        axis = axes[index]
        image = denormalize_image_tensor(images[index].detach().cpu()).permute(1, 2, 0).numpy()
        true_label_id = true_label_ids[index]
        true_label = (
            id_to_class[true_label_id]
            if id_to_class is not None and true_label_id in id_to_class
            else str(true_label_id)
        )
        predicted_label = predicted_labels[index]

        axis.imshow(image)
        axis.set_title(f"true: {true_label}\npred: {predicted_label}")
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return output_path


def ensure_parent_directory(path: Path) -> None:
    """Create the parent directory for an output file."""

    path.parent.mkdir(parents=True, exist_ok=True)

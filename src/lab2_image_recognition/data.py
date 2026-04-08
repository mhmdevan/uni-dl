"""Dataset discovery and loading metadata for Lab 2 image recognition."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split

from lab2_image_recognition.config import (
    DATA_DIR,
    RANDOM_SEED,
    SUPPORTED_DATASETS,
    SUPPORTED_IMAGE_SUFFIXES,
    TEST_SIZE,
    Lab2DatasetConfig,
    get_lab2_dataset_config,
)


class Lab2DatasetError(ValueError):
    """Raised when a Lab 2 image dataset is missing or malformed."""


@dataclass(frozen=True)
class ImageSample:
    """One labeled image file discovered on disk."""

    path: Path
    label_id: int
    label_name: str


@dataclass(frozen=True)
class DiscoveredLab2Dataset:
    """Labeled image samples and class metadata for one dataset."""

    config: Lab2DatasetConfig
    train_samples: tuple[ImageSample, ...]
    test_samples: tuple[ImageSample, ...]
    class_to_id: dict[str, int]
    id_to_class: dict[int, str]

    @property
    def num_classes(self) -> int:
        return len(self.class_to_id)

    @property
    def has_predefined_test_split(self) -> bool:
        return bool(self.test_samples)


@dataclass(frozen=True)
class Lab2DataSplit:
    """Train/test split ready for model training."""

    config: Lab2DatasetConfig
    train_samples: tuple[ImageSample, ...]
    test_samples: tuple[ImageSample, ...]
    class_to_id: dict[str, int]
    id_to_class: dict[int, str]
    used_predefined_test_split: bool

    @property
    def num_classes(self) -> int:
        return len(self.class_to_id)


def discover_available_lab2_datasets(data_dir: Path = DATA_DIR) -> dict[str, bool]:
    """Check which supported Lab 2 datasets are present locally."""

    return {
        dataset_name: get_lab2_dataset_config(dataset_name, data_dir).root_dir.exists()
        for dataset_name in SUPPORTED_DATASETS
    }


def discover_lab2_dataset(
    dataset_name: str,
    data_dir: Path = DATA_DIR,
) -> DiscoveredLab2Dataset:
    """Discover labeled image files and labels for a supported Lab 2 dataset."""

    config = get_lab2_dataset_config(dataset_name, data_dir)
    if not config.root_dir.exists():
        raise Lab2DatasetError(f"Dataset root does not exist: {config.root_dir}")

    train_samples, class_to_id = discover_labeled_image_samples(config.labeled_train_dir)
    if not train_samples:
        raise Lab2DatasetError(f"No training images found in: {config.labeled_train_dir}")

    test_samples: tuple[ImageSample, ...] = ()
    if config.labeled_test_dir is not None:
        test_samples, _ = discover_labeled_image_samples(
            config.labeled_test_dir,
            class_to_id=class_to_id,
        )

    id_to_class = {label_id: label_name for label_name, label_id in class_to_id.items()}
    return DiscoveredLab2Dataset(
        config=config,
        train_samples=train_samples,
        test_samples=test_samples,
        class_to_id=class_to_id,
        id_to_class=id_to_class,
    )


def discover_labeled_image_samples(
    class_root_dir: Path,
    class_to_id: dict[str, int] | None = None,
) -> tuple[tuple[ImageSample, ...], dict[str, int]]:
    """Discover image files in class-subdirectory format."""

    if not class_root_dir.exists():
        raise Lab2DatasetError(f"Class root directory does not exist: {class_root_dir}")

    class_dirs = sorted(
        [path for path in class_root_dir.iterdir() if path.is_dir()],
        key=lambda path: natural_class_key(path.name),
    )
    if not class_dirs:
        raise Lab2DatasetError(f"No class directories found in: {class_root_dir}")

    resolved_class_to_id = class_to_id or create_label_mappings(
        [class_dir.name for class_dir in class_dirs]
    )[0]
    samples: list[ImageSample] = []

    for class_dir in class_dirs:
        if class_dir.name not in resolved_class_to_id:
            raise Lab2DatasetError(
                f"Unknown class '{class_dir.name}' in directory: {class_root_dir}"
            )

        label_id = resolved_class_to_id[class_dir.name]
        for image_path in iter_image_files(class_dir):
            samples.append(
                ImageSample(
                    path=image_path,
                    label_id=label_id,
                    label_name=class_dir.name,
                )
            )

    if not samples:
        raise Lab2DatasetError(f"No image files found in class directories: {class_root_dir}")

    return tuple(samples), resolved_class_to_id


def create_label_mappings(class_names: list[str] | tuple[str, ...]) -> tuple[dict[str, int], dict[int, str]]:
    """Create stable label mappings from discovered class names."""

    if not class_names:
        raise Lab2DatasetError("Cannot create label mappings from an empty class list")

    ordered_class_names = sorted(set(class_names), key=natural_class_key)
    class_to_id = {class_name: index for index, class_name in enumerate(ordered_class_names)}
    id_to_class = {label_id: class_name for class_name, label_id in class_to_id.items()}
    return class_to_id, id_to_class


def split_lab2_dataset(
    dataset: DiscoveredLab2Dataset,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Lab2DataSplit:
    """Return a train/test split, using the predefined split when it exists."""

    validate_test_size(test_size)

    if dataset.has_predefined_test_split:
        return Lab2DataSplit(
            config=dataset.config,
            train_samples=dataset.train_samples,
            test_samples=dataset.test_samples,
            class_to_id=dataset.class_to_id,
            id_to_class=dataset.id_to_class,
            used_predefined_test_split=True,
        )

    labels = [sample.label_id for sample in dataset.train_samples]
    try:
        train_samples, test_samples = train_test_split(
            dataset.train_samples,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
    except ValueError as exc:
        raise Lab2DatasetError(f"Could not create stratified train/test split: {exc}") from exc

    return Lab2DataSplit(
        config=dataset.config,
        train_samples=tuple(train_samples),
        test_samples=tuple(test_samples),
        class_to_id=dataset.class_to_id,
        id_to_class=dataset.id_to_class,
        used_predefined_test_split=False,
    )


def iter_image_files(directory: Path) -> tuple[Path, ...]:
    """Return image files in a directory, sorted for reproducible discovery."""

    return tuple(
        sorted(
            [
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
            ],
            key=lambda path: natural_file_key(path.name),
        )
    )


def summarize_discovered_dataset(dataset: DiscoveredLab2Dataset) -> dict[str, object]:
    """Create a compact summary useful for logs, reports, and tests."""

    train_counts = Counter(sample.label_name for sample in dataset.train_samples)
    test_counts = Counter(sample.label_name for sample in dataset.test_samples)

    return {
        "name": dataset.config.name,
        "task_type": dataset.config.task_type,
        "variant_rule": dataset.config.variant_rule,
        "root_dir": str(dataset.config.root_dir),
        "num_classes": dataset.num_classes,
        "train_size": len(dataset.train_samples),
        "test_size": len(dataset.test_samples),
        "has_predefined_test_split": dataset.has_predefined_test_split,
        "class_to_id": dataset.class_to_id,
        "train_class_distribution": dict(sorted(train_counts.items(), key=lambda item: item[0])),
        "test_class_distribution": dict(sorted(test_counts.items(), key=lambda item: item[0])),
        "source_url": dataset.config.source_url,
    }


def summarize_lab2_split(data_split: Lab2DataSplit) -> dict[str, object]:
    """Summarize the effective train/test split."""

    train_counts = Counter(sample.label_name for sample in data_split.train_samples)
    test_counts = Counter(sample.label_name for sample in data_split.test_samples)

    return {
        "name": data_split.config.name,
        "num_classes": data_split.num_classes,
        "train_size": len(data_split.train_samples),
        "test_size": len(data_split.test_samples),
        "used_predefined_test_split": data_split.used_predefined_test_split,
        "class_to_id": data_split.class_to_id,
        "train_class_distribution": dict(sorted(train_counts.items(), key=lambda item: item[0])),
        "test_class_distribution": dict(sorted(test_counts.items(), key=lambda item: item[0])),
    }


def natural_class_key(value: str) -> tuple[int, int | str]:
    """Sort numeric class names numerically and other names lexicographically."""

    if value.isdigit():
        return (0, int(value))
    return (1, value)


def natural_file_key(value: str) -> tuple[int, int | str]:
    """Sort files like 2.png before 10.png while keeping non-numeric names stable."""

    stem = Path(value).stem
    if stem.isdigit():
        return (0, int(stem))
    return (1, value)


def validate_test_size(test_size: float) -> None:
    """Validate the configured test size."""

    if not 0 < test_size < 1:
        raise Lab2DatasetError("test_size must be between 0 and 1")

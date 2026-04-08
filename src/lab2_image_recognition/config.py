"""Configuration for Lab 2 image-recognition datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

MNIST_PNG = "mnist_png"
MASHTOTS_DATASET_V2 = "mashtots-dataset-v2"
SUPPORTED_DATASETS = (MNIST_PNG, MASHTOTS_DATASET_V2)

SUPPORTED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

MNIST_PNG_URL = "https://www.kaggle.com/datasets/jidhumohan/mnist-png"
MASHTOTS_DATASET_V2_URL = "https://www.kaggle.com/competitions/mashtots-dataset-v2"

RANDOM_SEED = 42
TEST_SIZE = 0.2

BATCH_SIZE = 32
NUM_WORKERS = 0
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
NUM_EPOCHS = 5
DEFAULT_DEVICE = "cpu"

RESIZE_SIZE = 256
CROP_SIZE = 244
IMAGE_CHANNELS = 3
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VISUALIZATION_MAX_IMAGES = 4

LINEAR_HIDDEN_DIM = 128
LINEAR_DROPOUT = 0.2

DEFAULT_RESNET_ARCHITECTURE = "resnet18"
SUPPORTED_RESNET_ARCHITECTURES = ("resnet18", "resnet50")
RESNET_FREEZE_BACKBONE = False
RESNET_USE_PRETRAINED = False

LAB2_METRICS_PATH = REPORTS_DIR / "lab2_metrics.json"
LAB2_PREDICTIONS_PATH = REPORTS_DIR / "lab2_predictions.png"
LAB2_LINEAR_CHECKPOINT_PATH = MODELS_DIR / "lab2_linear_best.pt"
LAB2_RESNET_CHECKPOINT_PATH = MODELS_DIR / "lab2_resnet_best.pt"


@dataclass(frozen=True)
class Lab2DatasetConfig:
    """Filesystem contract for one Lab 2 dataset."""

    name: str
    root_dir: Path
    labeled_train_dir: Path
    labeled_test_dir: Path | None
    source_url: str
    task_type: str
    variant_rule: str
    unlabeled_test_csv: Path | None = None


def get_lab2_dataset_config(
    dataset_name: str,
    data_dir: Path = DATA_DIR,
) -> Lab2DatasetConfig:
    """Return the expected local structure for a supported Lab 2 dataset."""

    if dataset_name == MNIST_PNG:
        root_dir = data_dir / MNIST_PNG
        return Lab2DatasetConfig(
            name=MNIST_PNG,
            root_dir=root_dir,
            labeled_train_dir=root_dir / "training",
            labeled_test_dir=root_dir / "testing",
            source_url=MNIST_PNG_URL,
            task_type="digit classification",
            variant_rule="odd student variants",
        )

    if dataset_name == MASHTOTS_DATASET_V2:
        root_dir = data_dir / MASHTOTS_DATASET_V2
        return Lab2DatasetConfig(
            name=MASHTOTS_DATASET_V2,
            root_dir=root_dir,
            labeled_train_dir=root_dir / "Train" / "Train",
            labeled_test_dir=None,
            unlabeled_test_csv=root_dir / "new_test" / "new_test.csv",
            source_url=MASHTOTS_DATASET_V2_URL,
            task_type="letter classification",
            variant_rule="even student variants",
        )

    supported = ", ".join(SUPPORTED_DATASETS)
    raise ValueError(f"Unsupported Lab 2 dataset '{dataset_name}'. Supported: {supported}")

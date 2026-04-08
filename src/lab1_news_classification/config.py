"""Configuration and stable constants for Lab 1."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "ag_news.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_METRICS_PATH = REPORTS_DIR / "lab1_metrics.json"
DEFAULT_CHECKPOINT_PATH = MODELS_DIR / "lab1_best_model.pt"

TEXT_COLUMN = "content"
LABEL_COLUMN = "category"
ENCODED_LABEL_COLUMN = "label"
REQUIRED_COLUMNS = (LABEL_COLUMN, TEXT_COLUMN)

LABEL_TO_ID = {
    "IT": 0,
    "business": 1,
    "crime": 2,
    "sport": 3,
}
ID_TO_LABEL = {label_id: label for label, label_id in LABEL_TO_ID.items()}
NUM_CLASSES = len(LABEL_TO_ID)

RANDOM_SEED = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

UNKNOWN_TOKEN_ID = 0
BATCH_SIZE = 64
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.2
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
MIN_FREQ = 1
EARLY_STOPPING_PATIENCE = 3

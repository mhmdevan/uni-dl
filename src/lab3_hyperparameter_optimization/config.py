"""Configuration objects and search parameter validation for Lab 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lab1_news_classification.config import (
    DEFAULT_DATASET_PATH,
    MIN_FREQ,
    MODELS_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from lab1_news_classification.model import SUPPORTED_ACTIVATIONS

LAB3_RECOMMENDED_BASE_MODEL = "lab1_news_classification.NewsClassifier"
LAB3_OBJECTIVE_METRIC = "validation_accuracy"
SUPPORTED_BASE_MODELS = (LAB3_RECOMMENDED_BASE_MODEL,)
SUPPORTED_OPTIMIZERS = ("SGD", "Adam", "RMSprop")
LAB3_GRID_CHECKPOINT_PATH = MODELS_DIR / "lab3_best_grid.pt"
LAB3_OPTUNA_CHECKPOINT_PATH = MODELS_DIR / "lab3_best_optuna.pt"
LAB3_GRID_RESULTS_PATH = REPORTS_DIR / "lab3_grid_results.json"
LAB3_OPTUNA_RESULTS_PATH = REPORTS_DIR / "lab3_optuna_results.json"
LAB3_COMPARISON_PATH = REPORTS_DIR / "lab3_comparison.json"
LAB3_SUMMARY_PATH = REPORTS_DIR / "lab3_summary.md"


@dataclass(frozen=True)
class Lab3ExperimentConfig:
    """High-level experiment settings fixed for the Lab 3 comparison."""

    dataset_path: Path = DEFAULT_DATASET_PATH
    base_model_key: str = LAB3_RECOMMENDED_BASE_MODEL
    objective_metric: str = LAB3_OBJECTIVE_METRIC
    test_size: float = TEST_SIZE
    validation_size: float = VALIDATION_SIZE
    random_seed: int = RANDOM_SEED
    num_classes: int = NUM_CLASSES
    min_freq: int = MIN_FREQ
    trial_epochs: int = 3
    final_train_epochs: int = 5
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.base_model_key not in SUPPORTED_BASE_MODELS:
            supported = ", ".join(SUPPORTED_BASE_MODELS)
            raise ValueError(f"base_model_key must be one of: {supported}")
        if self.objective_metric != LAB3_OBJECTIVE_METRIC:
            raise ValueError(f"objective_metric must be {LAB3_OBJECTIVE_METRIC}")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        if self.test_size + self.validation_size >= 1:
            raise ValueError("test_size + validation_size must be less than 1")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.min_freq <= 0:
            raise ValueError("min_freq must be positive")
        if self.trial_epochs <= 0:
            raise ValueError("trial_epochs must be positive")
        if self.final_train_epochs <= 0:
            raise ValueError("final_train_epochs must be positive")
        if not self.device:
            raise ValueError("device must be a non-empty string")


@dataclass(frozen=True)
class TrialHyperparameters:
    """Hyperparameters that vary across Lab 3 search trials."""

    learning_rate: float
    optimizer_name: str
    activation_name: str
    batch_size: int

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.optimizer_name not in SUPPORTED_OPTIMIZERS:
            supported = ", ".join(SUPPORTED_OPTIMIZERS)
            raise ValueError(f"optimizer_name must be one of: {supported}")
        if self.activation_name not in SUPPORTED_ACTIVATIONS:
            supported = ", ".join(SUPPORTED_ACTIVATIONS)
            raise ValueError(f"activation_name must be one of: {supported}")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

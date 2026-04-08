"""Retrain the best GridSearch and Optuna configurations for final testing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from lab1_news_classification.config import LABEL_TO_ID, TEXT_COLUMN
from lab1_news_classification.dataset import NewsDataset, create_news_dataloader
from lab1_news_classification.text import build_vocabulary
from lab1_news_classification.training import EpochMetrics, evaluate, set_random_seed, train_one_epoch
from lab3_hyperparameter_optimization.config import (
    LAB3_GRID_CHECKPOINT_PATH,
    LAB3_OPTUNA_CHECKPOINT_PATH,
    Lab3ExperimentConfig,
    TrialHyperparameters,
)
from lab3_hyperparameter_optimization.data import PreparedNewsHpoData
from lab3_hyperparameter_optimization.factories import create_news_model, create_optimizer
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult


@dataclass(frozen=True)
class FinalModelTrainingResult:
    """Final retrained model metrics and persisted checkpoint metadata."""

    algorithm_name: str
    hyperparameters: TrialHyperparameters
    epochs: int
    train_metrics: EpochMetrics
    test_metrics: EpochMetrics
    checkpoint_path: Path


def retrain_best_configuration(
    prepared_data: PreparedNewsHpoData,
    *,
    algorithm_name: str,
    hyperparameters: TrialHyperparameters,
    checkpoint_path: Path,
    experiment_config: Lab3ExperimentConfig | None = None,
    criterion: nn.Module | None = None,
    vocab_builder=build_vocabulary,
) -> FinalModelTrainingResult:
    """Retrain the chosen hyperparameters on train+validation and evaluate on test."""

    resolved_config = experiment_config or Lab3ExperimentConfig()
    resolved_criterion = criterion or nn.CrossEntropyLoss()
    set_random_seed(resolved_config.random_seed)

    combined_train_df = pd.concat(
        [prepared_data.data_split.train, prepared_data.data_split.validation],
        ignore_index=True,
    )
    vocab = vocab_builder(
        combined_train_df[TEXT_COLUMN],
        tokenizer=prepared_data.tokenizer,
        min_freq=resolved_config.min_freq,
    )
    train_dataset = NewsDataset(combined_train_df, prepared_data.tokenizer, vocab)
    test_dataset = NewsDataset(prepared_data.data_split.test, prepared_data.tokenizer, vocab)
    train_loader = create_news_dataloader(
        train_dataset,
        batch_size=hyperparameters.batch_size,
        shuffle=True,
    )
    test_loader = create_news_dataloader(
        test_dataset,
        batch_size=hyperparameters.batch_size,
        shuffle=False,
    )

    model = create_news_model(
        vocab_size=len(vocab),
        trial_hyperparameters=hyperparameters,
        num_classes=resolved_config.num_classes,
    )
    optimizer = create_optimizer(
        hyperparameters.optimizer_name,
        model.parameters(),
        learning_rate=hyperparameters.learning_rate,
    )

    train_metrics: EpochMetrics | None = None
    for _ in range(resolved_config.final_train_epochs):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            resolved_criterion,
            optimizer,
            device=resolved_config.device,
        )

    if train_metrics is None:
        raise RuntimeError("Final retraining did not execute any epochs")

    test_metrics = evaluate(
        model,
        test_loader,
        resolved_criterion,
        device=resolved_config.device,
    )
    save_final_checkpoint(
        checkpoint_path=checkpoint_path,
        algorithm_name=algorithm_name,
        model=model,
        vocab=vocab,
        hyperparameters=hyperparameters,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )

    return FinalModelTrainingResult(
        algorithm_name=algorithm_name,
        hyperparameters=hyperparameters,
        epochs=resolved_config.final_train_epochs,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        checkpoint_path=checkpoint_path,
    )


def retrain_best_configurations(
    prepared_data: PreparedNewsHpoData,
    grid_result: GridSearchResult,
    optuna_result: OptunaSearchResult,
    *,
    experiment_config: Lab3ExperimentConfig | None = None,
    grid_checkpoint_path: Path = LAB3_GRID_CHECKPOINT_PATH,
    optuna_checkpoint_path: Path = LAB3_OPTUNA_CHECKPOINT_PATH,
    criterion: nn.Module | None = None,
    vocab_builder=build_vocabulary,
) -> tuple[FinalModelTrainingResult, FinalModelTrainingResult]:
    """Retrain the best GridSearch and Optuna configurations on the full train split."""

    resolved_config = experiment_config or Lab3ExperimentConfig()
    grid_final = retrain_best_configuration(
        prepared_data,
        algorithm_name="GridSearch",
        hyperparameters=grid_result.best_result.hyperparameters,
        checkpoint_path=grid_checkpoint_path,
        experiment_config=resolved_config,
        criterion=criterion,
        vocab_builder=vocab_builder,
    )
    optuna_final = retrain_best_configuration(
        prepared_data,
        algorithm_name="Optuna",
        hyperparameters=optuna_result.best_result.hyperparameters,
        checkpoint_path=optuna_checkpoint_path,
        experiment_config=resolved_config,
        criterion=criterion,
        vocab_builder=vocab_builder,
    )
    return grid_final, optuna_final


def save_final_checkpoint(
    *,
    checkpoint_path: Path,
    algorithm_name: str,
    model: torch.nn.Module,
    vocab: Any,
    hyperparameters: TrialHyperparameters,
    train_metrics: EpochMetrics,
    test_metrics: EpochMetrics,
) -> None:
    """Persist the final trained model and evaluation metadata."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algorithm_name": algorithm_name,
            "model_state_dict": model.state_dict(),
            "vocab": vocab,
            "hyperparameters": asdict(hyperparameters),
            "train_metrics": asdict(train_metrics),
            "test_metrics": asdict(test_metrics),
            "label_to_id": LABEL_TO_ID,
        },
        checkpoint_path,
    )

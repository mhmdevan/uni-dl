"""Objective function shared by GridSearch and Optuna in Lab 3."""

from __future__ import annotations

import time
from dataclasses import dataclass

from torch import nn

from lab1_news_classification.training import EpochMetrics, evaluate, set_random_seed, train_one_epoch
from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig, TrialHyperparameters
from lab3_hyperparameter_optimization.data import (
    PreparedNewsHpoData,
    build_news_hpo_dataloaders,
)
from lab3_hyperparameter_optimization.factories import create_news_model, create_optimizer
from lab3_hyperparameter_optimization.search_space import trial_hyperparameters_to_search_params


@dataclass(frozen=True)
class TrialObjectiveResult:
    """Detailed metrics captured for one HPO trial."""

    hyperparameters: TrialHyperparameters
    best_epoch: int
    train_metrics: EpochMetrics
    validation_metrics: EpochMetrics
    duration_seconds: float

    @property
    def objective_score(self) -> float:
        """Return the scalar score optimized by search algorithms."""

        return self.validation_metrics.accuracy

    @property
    def search_params(self) -> dict[str, float | int | str]:
        """Return notebook-style parameters for logging and reporting."""

        return trial_hyperparameters_to_search_params(self.hyperparameters)


def evaluate_trial_objective(
    prepared_data: PreparedNewsHpoData,
    trial_hyperparameters: TrialHyperparameters,
    *,
    experiment_config: Lab3ExperimentConfig | None = None,
    criterion: nn.Module | None = None,
) -> TrialObjectiveResult:
    """Train one trial configuration and return its best validation metrics."""

    resolved_config = experiment_config or Lab3ExperimentConfig()
    resolved_criterion = criterion or nn.CrossEntropyLoss()
    set_random_seed(resolved_config.random_seed)

    dataloaders = build_news_hpo_dataloaders(
        prepared_data,
        batch_size=trial_hyperparameters.batch_size,
        shuffle_train=True,
    )
    model = create_news_model(
        vocab_size=len(prepared_data.vocab),
        trial_hyperparameters=trial_hyperparameters,
        num_classes=resolved_config.num_classes,
    )
    optimizer = create_optimizer(
        trial_hyperparameters.optimizer_name,
        model.parameters(),
        learning_rate=trial_hyperparameters.learning_rate,
    )

    start_time = time.perf_counter()
    best_result: TrialObjectiveResult | None = None

    for epoch in range(1, resolved_config.trial_epochs + 1):
        train_metrics = train_one_epoch(
            model,
            dataloaders.train,
            resolved_criterion,
            optimizer,
            device=resolved_config.device,
        )
        validation_metrics = evaluate(
            model,
            dataloaders.validation,
            resolved_criterion,
            device=resolved_config.device,
        )
        elapsed = time.perf_counter() - start_time
        candidate_result = TrialObjectiveResult(
            hyperparameters=trial_hyperparameters,
            best_epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            duration_seconds=elapsed,
        )
        if is_better_trial_result(candidate_result, best_result):
            best_result = candidate_result

    if best_result is None:
        raise RuntimeError("Trial objective did not produce any result")

    return best_result


def is_better_trial_result(
    candidate: TrialObjectiveResult,
    current_best: TrialObjectiveResult | None,
) -> bool:
    """Compare two trial results using accuracy first and loss as tie-breaker."""

    if current_best is None:
        return True
    if candidate.validation_metrics.accuracy != current_best.validation_metrics.accuracy:
        return candidate.validation_metrics.accuracy > current_best.validation_metrics.accuracy
    if candidate.validation_metrics.loss != current_best.validation_metrics.loss:
        return candidate.validation_metrics.loss < current_best.validation_metrics.loss
    return candidate.best_epoch < current_best.best_epoch

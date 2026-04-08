"""Optuna-based search implementation for Lab 3."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig
from lab3_hyperparameter_optimization.data import PreparedNewsHpoData
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult, evaluate_trial_objective
from lab3_hyperparameter_optimization.search_space import (
    SEARCH_SPACE,
    get_search_space_size,
    validate_search_space,
)

ObjectiveEvaluator = Callable[..., TrialObjectiveResult]
StudyFactory = Callable[..., Any]


class HyperparameterSearchDependencyError(RuntimeError):
    """Raised when an optional search dependency is not installed."""


@dataclass(frozen=True)
class OptunaSearchResult:
    """Aggregate outcome of an Optuna study run."""

    trial_results: tuple[TrialObjectiveResult, ...]
    best_result: TrialObjectiveResult
    best_trial_number: int
    search_time_seconds: float

    @property
    def best_params(self) -> dict[str, float | int | str]:
        """Expose the best notebook-style parameter dictionary."""

        return self.best_result.search_params


def run_optuna_search(
    prepared_data: PreparedNewsHpoData,
    *,
    experiment_config: Lab3ExperimentConfig | None = None,
    search_space: Mapping[str, Sequence[Any]] = SEARCH_SPACE,
    n_trials: int | None = None,
    objective_evaluator: ObjectiveEvaluator = evaluate_trial_objective,
    study_factory: StudyFactory | None = None,
) -> OptunaSearchResult:
    """Run Optuna on the shared search space and return the best trial."""

    validate_search_space(search_space)
    resolved_config = experiment_config or Lab3ExperimentConfig()
    resolved_n_trials = n_trials or get_search_space_size(search_space)
    if resolved_n_trials <= 0:
        raise ValueError("n_trials must be positive")

    if study_factory is None:
        study_factory = create_default_study_factory()

    trial_results_by_number: dict[int, TrialObjectiveResult] = {}

    def objective(trial: Any) -> float:
        trial_hyperparameters = suggest_trial_hyperparameters(trial, search_space)
        result = objective_evaluator(
            prepared_data,
            trial_hyperparameters,
            experiment_config=resolved_config,
        )
        trial_results_by_number[trial.number] = result
        if hasattr(trial, "set_user_attr"):
            trial.set_user_attr("validation_accuracy", result.validation_metrics.accuracy)
            trial.set_user_attr("duration_seconds", result.duration_seconds)
        return result.objective_score

    study = study_factory(direction="maximize")
    start_time = time.perf_counter()
    study.optimize(objective, n_trials=resolved_n_trials)
    search_time_seconds = time.perf_counter() - start_time

    if not trial_results_by_number:
        raise RuntimeError("Optuna search did not evaluate any trials")

    best_trial_number = study.best_trial.number
    best_result = trial_results_by_number[best_trial_number]
    ordered_trial_results = tuple(
        trial_results_by_number[trial.number] for trial in getattr(study, "trials", [])
    )

    return OptunaSearchResult(
        trial_results=ordered_trial_results or tuple(trial_results_by_number.values()),
        best_result=best_result,
        best_trial_number=best_trial_number,
        search_time_seconds=search_time_seconds,
    )


def suggest_trial_hyperparameters(
    trial: Any,
    search_space: Mapping[str, Sequence[Any]] = SEARCH_SPACE,
):
    """Map Optuna categorical suggestions to the shared trial dataclass."""

    from lab3_hyperparameter_optimization.search_space import search_params_to_trial_hyperparameters

    search_params = {
        "lr": trial.suggest_categorical("lr", list(search_space["lr"])),
        "optimizer": trial.suggest_categorical("optimizer", list(search_space["optimizer"])),
        "activation": trial.suggest_categorical("activation", list(search_space["activation"])),
        "batch_size": trial.suggest_categorical("batch_size", list(search_space["batch_size"])),
    }
    return search_params_to_trial_hyperparameters(search_params)


def create_default_study_factory() -> StudyFactory:
    """Create a study factory backed by the real Optuna dependency."""

    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise HyperparameterSearchDependencyError(
            "optuna is required for Lab 3 Optuna search. Install project dependencies first."
        ) from exc

    return optuna.create_study

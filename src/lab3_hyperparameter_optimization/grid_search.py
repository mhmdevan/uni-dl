"""GridSearch implementation for Lab 3 hyperparameter optimization."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig
from lab3_hyperparameter_optimization.data import PreparedNewsHpoData
from lab3_hyperparameter_optimization.objective import (
    TrialObjectiveResult,
    evaluate_trial_objective,
    is_better_trial_result,
)
from lab3_hyperparameter_optimization.search_space import (
    SEARCH_SPACE,
    iter_search_space,
    search_params_to_trial_hyperparameters,
)

ObjectiveRunner = Callable[..., TrialObjectiveResult]


@dataclass(frozen=True)
class GridSearchResult:
    """Aggregate outcome of evaluating every search space combination."""

    trial_results: tuple[TrialObjectiveResult, ...]
    best_result: TrialObjectiveResult
    search_time_seconds: float

    @property
    def best_params(self) -> dict[str, float | int | str]:
        """Expose the best notebook-style parameter dictionary."""

        return self.best_result.search_params


def run_grid_search(
    prepared_data: PreparedNewsHpoData,
    *,
    experiment_config: Lab3ExperimentConfig | None = None,
    search_space: Mapping[str, Sequence[Any]] = SEARCH_SPACE,
    objective_runner: ObjectiveRunner = evaluate_trial_objective,
) -> GridSearchResult:
    """Evaluate every grid combination and return the best trial result."""

    resolved_config = experiment_config or Lab3ExperimentConfig()
    start_time = time.perf_counter()

    trial_results: list[TrialObjectiveResult] = []
    best_result: TrialObjectiveResult | None = None

    for search_params in iter_search_space(search_space):
        trial_hyperparameters = search_params_to_trial_hyperparameters(search_params)
        result = objective_runner(
            prepared_data,
            trial_hyperparameters,
            experiment_config=resolved_config,
        )
        trial_results.append(result)
        if is_better_trial_result(result, best_result):
            best_result = result

    if best_result is None:
        raise ValueError("Grid search requires at least one parameter combination")

    return GridSearchResult(
        trial_results=tuple(trial_results),
        best_result=best_result,
        search_time_seconds=time.perf_counter() - start_time,
    )

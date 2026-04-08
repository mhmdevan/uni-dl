"""Comparison helpers for GridSearch and Optuna results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class SearchResultLike(Protocol):
    """Minimal protocol shared by GridSearch and Optuna result types."""

    trial_results: tuple
    search_time_seconds: float
    best_params: dict[str, float | int | str]
    best_result: object


@dataclass(frozen=True)
class SearchAlgorithmSummary:
    """Comparable summary for one search algorithm."""

    algorithm_name: str
    best_validation_accuracy: float
    final_test_accuracy: float | None
    search_time_seconds: float
    best_params: dict[str, float | int | str]
    trial_count: int


@dataclass(frozen=True)
class SearchComparisonResult:
    """High-level comparison table between two HPO strategies."""

    grid_search: SearchAlgorithmSummary
    optuna: SearchAlgorithmSummary
    validation_winner: str
    final_test_winner: str | None
    runtime_winner: str


def compare_search_algorithms(
    grid_result: SearchResultLike,
    optuna_result: SearchResultLike,
    *,
    grid_final_test_accuracy: float | None = None,
    optuna_final_test_accuracy: float | None = None,
) -> SearchComparisonResult:
    """Build a side-by-side comparison of GridSearch and Optuna."""

    grid_summary = SearchAlgorithmSummary(
        algorithm_name="GridSearch",
        best_validation_accuracy=grid_result.best_result.validation_metrics.accuracy,
        final_test_accuracy=grid_final_test_accuracy,
        search_time_seconds=grid_result.search_time_seconds,
        best_params=grid_result.best_params,
        trial_count=len(grid_result.trial_results),
    )
    optuna_summary = SearchAlgorithmSummary(
        algorithm_name="Optuna",
        best_validation_accuracy=optuna_result.best_result.validation_metrics.accuracy,
        final_test_accuracy=optuna_final_test_accuracy,
        search_time_seconds=optuna_result.search_time_seconds,
        best_params=optuna_result.best_params,
        trial_count=len(optuna_result.trial_results),
    )

    return SearchComparisonResult(
        grid_search=grid_summary,
        optuna=optuna_summary,
        validation_winner=pick_higher_is_better_winner(
            grid_summary.algorithm_name,
            grid_summary.best_validation_accuracy,
            optuna_summary.algorithm_name,
            optuna_summary.best_validation_accuracy,
        ),
        final_test_winner=pick_optional_higher_is_better_winner(
            grid_summary.algorithm_name,
            grid_summary.final_test_accuracy,
            optuna_summary.algorithm_name,
            optuna_summary.final_test_accuracy,
        ),
        runtime_winner=pick_lower_is_better_winner(
            grid_summary.algorithm_name,
            grid_summary.search_time_seconds,
            optuna_summary.algorithm_name,
            optuna_summary.search_time_seconds,
        ),
    )


def pick_higher_is_better_winner(
    left_name: str,
    left_value: float,
    right_name: str,
    right_value: float,
) -> str:
    """Return the higher-scoring winner, or tie."""

    if left_value > right_value:
        return left_name
    if right_value > left_value:
        return right_name
    return "tie"


def pick_optional_higher_is_better_winner(
    left_name: str,
    left_value: float | None,
    right_name: str,
    right_value: float | None,
) -> str | None:
    """Return the test-accuracy winner when both values are available."""

    if left_value is None or right_value is None:
        return None
    return pick_higher_is_better_winner(left_name, left_value, right_name, right_value)


def pick_lower_is_better_winner(
    left_name: str,
    left_value: float,
    right_name: str,
    right_value: float,
) -> str:
    """Return the faster algorithm, or tie."""

    if left_value < right_value:
        return left_name
    if right_value < left_value:
        return right_name
    return "tie"

"""Artifact writers for Lab 3 search results and final comparison."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lab3_hyperparameter_optimization.comparison import SearchComparisonResult
from lab3_hyperparameter_optimization.config import (
    LAB3_COMPARISON_PATH,
    LAB3_GRID_RESULTS_PATH,
    LAB3_OPTUNA_RESULTS_PATH,
    LAB3_SUMMARY_PATH,
)
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult
from lab3_hyperparameter_optimization.retrain import FinalModelTrainingResult
from lab3_hyperparameter_optimization.search_space import SEARCH_SPACE


@dataclass(frozen=True)
class Lab3ReportArtifacts:
    """Filesystem locations of generated Lab 3 reports."""

    grid_results_path: Path
    optuna_results_path: Path
    comparison_path: Path
    summary_path: Path


def write_lab3_reports(
    *,
    grid_result: GridSearchResult,
    optuna_result: OptunaSearchResult,
    comparison: SearchComparisonResult,
    grid_final: FinalModelTrainingResult,
    optuna_final: FinalModelTrainingResult,
    grid_results_path: Path = LAB3_GRID_RESULTS_PATH,
    optuna_results_path: Path = LAB3_OPTUNA_RESULTS_PATH,
    comparison_path: Path = LAB3_COMPARISON_PATH,
    summary_path: Path = LAB3_SUMMARY_PATH,
    search_space: dict[str, list[Any]] = SEARCH_SPACE,
) -> Lab3ReportArtifacts:
    """Write JSON and Markdown artifacts for the completed Lab 3 run."""

    write_json(
        grid_results_path,
        build_grid_results_payload(grid_result, grid_final, search_space=search_space),
    )
    write_json(
        optuna_results_path,
        build_optuna_results_payload(optuna_result, optuna_final, search_space=search_space),
    )
    write_json(
        comparison_path,
        build_comparison_payload(comparison, grid_final, optuna_final, search_space=search_space),
    )
    write_text(
        summary_path,
        build_summary_markdown(
            grid_result=grid_result,
            optuna_result=optuna_result,
            comparison=comparison,
            grid_final=grid_final,
            optuna_final=optuna_final,
            search_space=search_space,
        ),
    )
    return Lab3ReportArtifacts(
        grid_results_path=grid_results_path,
        optuna_results_path=optuna_results_path,
        comparison_path=comparison_path,
        summary_path=summary_path,
    )


def build_grid_results_payload(
    grid_result: GridSearchResult,
    grid_final: FinalModelTrainingResult,
    *,
    search_space: dict[str, list[Any]] = SEARCH_SPACE,
) -> dict[str, Any]:
    """Serialize GridSearch results and final model metrics."""

    return {
        "algorithm": "GridSearch",
        "search_space": search_space,
        "trial_count": len(grid_result.trial_results),
        "search_time_seconds": grid_result.search_time_seconds,
        "best_params": grid_result.best_params,
        "best_result": serialize_trial_objective_result(grid_result.best_result),
        "trial_results": [serialize_trial_objective_result(result) for result in grid_result.trial_results],
        "final_model": serialize_final_model_training_result(grid_final),
    }


def build_optuna_results_payload(
    optuna_result: OptunaSearchResult,
    optuna_final: FinalModelTrainingResult,
    *,
    search_space: dict[str, list[Any]] = SEARCH_SPACE,
) -> dict[str, Any]:
    """Serialize Optuna results and final model metrics."""

    return {
        "algorithm": "Optuna",
        "search_space": search_space,
        "trial_count": len(optuna_result.trial_results),
        "best_trial_number": optuna_result.best_trial_number,
        "search_time_seconds": optuna_result.search_time_seconds,
        "best_params": optuna_result.best_params,
        "best_result": serialize_trial_objective_result(optuna_result.best_result),
        "trial_results": [serialize_trial_objective_result(result) for result in optuna_result.trial_results],
        "final_model": serialize_final_model_training_result(optuna_final),
    }


def build_comparison_payload(
    comparison: SearchComparisonResult,
    grid_final: FinalModelTrainingResult,
    optuna_final: FinalModelTrainingResult,
    *,
    search_space: dict[str, list[Any]] = SEARCH_SPACE,
) -> dict[str, Any]:
    """Serialize the side-by-side algorithm comparison."""

    return {
        "search_space": search_space,
        "grid_search": asdict(comparison.grid_search),
        "optuna": asdict(comparison.optuna),
        "grid_final_model": serialize_final_model_training_result(grid_final),
        "optuna_final_model": serialize_final_model_training_result(optuna_final),
        "validation_winner": comparison.validation_winner,
        "final_test_winner": comparison.final_test_winner,
        "runtime_winner": comparison.runtime_winner,
    }


def build_summary_markdown(
    *,
    grid_result: GridSearchResult,
    optuna_result: OptunaSearchResult,
    comparison: SearchComparisonResult,
    grid_final: FinalModelTrainingResult,
    optuna_final: FinalModelTrainingResult,
    search_space: dict[str, list[Any]] = SEARCH_SPACE,
) -> str:
    """Build a human-readable Markdown summary for lab submission."""

    search_space_block = json.dumps(search_space, ensure_ascii=False, indent=2, sort_keys=True)
    return "\n".join(
        [
            "# Lab 3 Summary",
            "",
            "## Search Space",
            "```json",
            search_space_block,
            "```",
            "",
            "## GridSearch",
            f"- Trials: {len(grid_result.trial_results)}",
            f"- Best params: `{json.dumps(grid_result.best_params, ensure_ascii=False, sort_keys=True)}`",
            f"- Best validation accuracy: {grid_result.best_result.validation_metrics.accuracy:.4f}",
            f"- Final test accuracy: {grid_final.test_metrics.accuracy:.4f}",
            f"- Total time (seconds): {grid_result.search_time_seconds:.4f}",
            "",
            "## Optuna",
            f"- Trials: {len(optuna_result.trial_results)}",
            f"- Best trial number: {optuna_result.best_trial_number}",
            f"- Best params: `{json.dumps(optuna_result.best_params, ensure_ascii=False, sort_keys=True)}`",
            f"- Best validation accuracy: {optuna_result.best_result.validation_metrics.accuracy:.4f}",
            f"- Final test accuracy: {optuna_final.test_metrics.accuracy:.4f}",
            f"- Total time (seconds): {optuna_result.search_time_seconds:.4f}",
            "",
            "## Comparison",
            f"- Validation winner: {comparison.validation_winner}",
            f"- Final test winner: {comparison.final_test_winner or 'n/a'}",
            f"- Runtime winner: {comparison.runtime_winner}",
        ]
    )


def serialize_trial_objective_result(result: TrialObjectiveResult) -> dict[str, Any]:
    """Convert one trial result into a JSON-safe dictionary."""

    return {
        "hyperparameters": asdict(result.hyperparameters),
        "search_params": result.search_params,
        "best_epoch": result.best_epoch,
        "train_metrics": asdict(result.train_metrics),
        "validation_metrics": asdict(result.validation_metrics),
        "objective_score": result.objective_score,
        "duration_seconds": result.duration_seconds,
    }


def serialize_final_model_training_result(result: FinalModelTrainingResult) -> dict[str, Any]:
    """Convert the final retraining result into a JSON-safe dictionary."""

    return {
        "algorithm_name": result.algorithm_name,
        "hyperparameters": asdict(result.hyperparameters),
        "epochs": result.epochs,
        "train_metrics": asdict(result.train_metrics),
        "test_metrics": asdict(result.test_metrics),
        "checkpoint_path": str(result.checkpoint_path),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting."""

    ensure_parent_directory(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    """Write a plain text or Markdown artifact."""

    ensure_parent_directory(path)
    path.write_text(content, encoding="utf-8")


def ensure_parent_directory(path: Path) -> None:
    """Create parent folders when needed."""

    path.parent.mkdir(parents=True, exist_ok=True)

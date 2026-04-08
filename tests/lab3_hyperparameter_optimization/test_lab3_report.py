from __future__ import annotations

import json
from pathlib import Path

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.comparison import compare_search_algorithms
from lab3_hyperparameter_optimization.config import TrialHyperparameters
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult
from lab3_hyperparameter_optimization.report import build_summary_markdown, write_lab3_reports
from lab3_hyperparameter_optimization.retrain import FinalModelTrainingResult


def make_trial_result(
    *,
    accuracy: float,
    optimizer_name: str,
    activation_name: str,
) -> TrialObjectiveResult:
    return TrialObjectiveResult(
        hyperparameters=TrialHyperparameters(
            learning_rate=0.01,
            optimizer_name=optimizer_name,
            activation_name=activation_name,
            batch_size=32,
        ),
        best_epoch=2,
        train_metrics=EpochMetrics(loss=0.3, accuracy=0.7),
        validation_metrics=EpochMetrics(loss=1.0 - accuracy, accuracy=accuracy),
        duration_seconds=0.5,
    )


def make_final_result(name: str, path: Path, accuracy: float) -> FinalModelTrainingResult:
    return FinalModelTrainingResult(
        algorithm_name=name,
        hyperparameters=TrialHyperparameters(
            learning_rate=0.01,
            optimizer_name="Adam",
            activation_name="ELU",
            batch_size=32,
        ),
        epochs=5,
        train_metrics=EpochMetrics(loss=0.2, accuracy=0.8),
        test_metrics=EpochMetrics(loss=1.0 - accuracy, accuracy=accuracy),
        checkpoint_path=path,
    )


def test_write_lab3_reports_saves_json_and_markdown_artifacts(tmp_path: Path) -> None:
    grid_best = make_trial_result(accuracy=0.82, optimizer_name="Adam", activation_name="ReLU")
    optuna_best = make_trial_result(accuracy=0.84, optimizer_name="RMSprop", activation_name="ELU")
    grid_result = GridSearchResult(
        trial_results=(grid_best,),
        best_result=grid_best,
        search_time_seconds=12.3,
    )
    optuna_result = OptunaSearchResult(
        trial_results=(optuna_best,),
        best_result=optuna_best,
        best_trial_number=0,
        search_time_seconds=9.4,
    )
    grid_final = make_final_result("GridSearch", tmp_path / "grid.pt", 0.8)
    optuna_final = make_final_result("Optuna", tmp_path / "optuna.pt", 0.81)
    comparison = compare_search_algorithms(
        grid_result,
        optuna_result,
        grid_final_test_accuracy=grid_final.test_metrics.accuracy,
        optuna_final_test_accuracy=optuna_final.test_metrics.accuracy,
    )

    artifacts = write_lab3_reports(
        grid_result=grid_result,
        optuna_result=optuna_result,
        comparison=comparison,
        grid_final=grid_final,
        optuna_final=optuna_final,
        grid_results_path=tmp_path / "lab3_grid_results.json",
        optuna_results_path=tmp_path / "lab3_optuna_results.json",
        comparison_path=tmp_path / "lab3_comparison.json",
        summary_path=tmp_path / "lab3_summary.md",
    )

    assert artifacts.grid_results_path.exists()
    assert artifacts.optuna_results_path.exists()
    assert artifacts.comparison_path.exists()
    assert artifacts.summary_path.exists()
    comparison_payload = json.loads(artifacts.comparison_path.read_text(encoding="utf-8"))
    assert comparison_payload["runtime_winner"] == "Optuna"
    assert "GridSearch" in artifacts.summary_path.read_text(encoding="utf-8")


def test_build_summary_markdown_includes_required_sections(tmp_path: Path) -> None:
    grid_best = make_trial_result(accuracy=0.8, optimizer_name="Adam", activation_name="ReLU")
    optuna_best = make_trial_result(accuracy=0.81, optimizer_name="RMSprop", activation_name="ELU")
    grid_result = GridSearchResult(
        trial_results=(grid_best,),
        best_result=grid_best,
        search_time_seconds=10.0,
    )
    optuna_result = OptunaSearchResult(
        trial_results=(optuna_best,),
        best_result=optuna_best,
        best_trial_number=0,
        search_time_seconds=8.0,
    )
    grid_final = make_final_result("GridSearch", tmp_path / "grid.pt", 0.79)
    optuna_final = make_final_result("Optuna", tmp_path / "optuna.pt", 0.82)
    comparison = compare_search_algorithms(
        grid_result,
        optuna_result,
        grid_final_test_accuracy=0.79,
        optuna_final_test_accuracy=0.82,
    )

    summary = build_summary_markdown(
        grid_result=grid_result,
        optuna_result=optuna_result,
        comparison=comparison,
        grid_final=grid_final,
        optuna_final=optuna_final,
    )

    assert "# Lab 3 Summary" in summary
    assert "## Search Space" in summary
    assert "## GridSearch" in summary
    assert "## Optuna" in summary
    assert "## Comparison" in summary

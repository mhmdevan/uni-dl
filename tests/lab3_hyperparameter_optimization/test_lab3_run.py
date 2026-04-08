from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.comparison import SearchAlgorithmSummary, SearchComparisonResult
from lab3_hyperparameter_optimization.config import TrialHyperparameters
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult
from lab3_hyperparameter_optimization.retrain import FinalModelTrainingResult
from lab3_hyperparameter_optimization.run import run_lab3_experiment


def make_trial_result(accuracy: float, optimizer_name: str) -> TrialObjectiveResult:
    return TrialObjectiveResult(
        hyperparameters=TrialHyperparameters(
            learning_rate=0.01,
            optimizer_name=optimizer_name,
            activation_name="ReLU",
            batch_size=32,
        ),
        best_epoch=1,
        train_metrics=EpochMetrics(loss=0.3, accuracy=0.7),
        validation_metrics=EpochMetrics(loss=1.0 - accuracy, accuracy=accuracy),
        duration_seconds=0.1,
    )


def make_final_result(name: str, checkpoint_path: Path, accuracy: float) -> FinalModelTrainingResult:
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
        checkpoint_path=checkpoint_path,
    )


def test_run_lab3_experiment_orchestrates_data_search_retrain_and_reporting(tmp_path: Path) -> None:
    grid_result = GridSearchResult(
        trial_results=(make_trial_result(0.81, "Adam"),),
        best_result=make_trial_result(0.81, "Adam"),
        search_time_seconds=10.0,
    )
    optuna_result = OptunaSearchResult(
        trial_results=(make_trial_result(0.83, "RMSprop"),),
        best_result=make_trial_result(0.83, "RMSprop"),
        best_trial_number=0,
        search_time_seconds=8.0,
    )
    grid_final = make_final_result("GridSearch", tmp_path / "grid.pt", 0.8)
    optuna_final = make_final_result("Optuna", tmp_path / "optuna.pt", 0.82)
    comparison = SearchComparisonResult(
        grid_search=SearchAlgorithmSummary(
            algorithm_name="GridSearch",
            best_validation_accuracy=0.81,
            final_test_accuracy=0.8,
            search_time_seconds=10.0,
            best_params=grid_result.best_params,
            trial_count=1,
        ),
        optuna=SearchAlgorithmSummary(
            algorithm_name="Optuna",
            best_validation_accuracy=0.83,
            final_test_accuracy=0.82,
            search_time_seconds=8.0,
            best_params=optuna_result.best_params,
            trial_count=1,
        ),
        validation_winner="Optuna",
        final_test_winner="Optuna",
        runtime_winner="Optuna",
    )

    result = run_lab3_experiment(
        data_preparer=lambda **kwargs: SimpleNamespace(),
        grid_runner=lambda prepared_data, experiment_config: grid_result,
        optuna_runner=lambda prepared_data, experiment_config: optuna_result,
        retrain_runner=lambda prepared_data, grid_result, optuna_result, experiment_config: (
            grid_final,
            optuna_final,
        ),
        comparison_builder=lambda grid_result, optuna_result, grid_final_test_accuracy, optuna_final_test_accuracy: comparison,
        report_writer=lambda **kwargs: SimpleNamespace(
            comparison_path=tmp_path / "comparison.json",
            summary_path=tmp_path / "summary.md",
        ),
    )

    assert result.grid_result.best_params["optimizer"] == "Adam"
    assert result.optuna_result.best_params["optimizer"] == "RMSprop"
    assert result.comparison.runtime_winner == "Optuna"
    assert result.artifacts.summary_path == tmp_path / "summary.md"

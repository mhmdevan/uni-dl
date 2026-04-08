"""Command-line entrypoint for the full Lab 3 experiment."""

from __future__ import annotations

from dataclasses import dataclass

from lab3_hyperparameter_optimization.comparison import SearchComparisonResult, compare_search_algorithms
from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig
from lab3_hyperparameter_optimization.data import PreparedNewsHpoData, prepare_news_hpo_data
from lab3_hyperparameter_optimization.grid_search import GridSearchResult, run_grid_search
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult, run_optuna_search
from lab3_hyperparameter_optimization.report import Lab3ReportArtifacts, write_lab3_reports
from lab3_hyperparameter_optimization.retrain import (
    FinalModelTrainingResult,
    retrain_best_configurations,
)


@dataclass(frozen=True)
class Lab3RunResult:
    """Aggregate outcome of the full Lab 3 execution pipeline."""

    grid_result: GridSearchResult
    optuna_result: OptunaSearchResult
    grid_final: FinalModelTrainingResult
    optuna_final: FinalModelTrainingResult
    comparison: SearchComparisonResult
    artifacts: Lab3ReportArtifacts


def run_lab3_experiment(
    config: Lab3ExperimentConfig | None = None,
    *,
    data_preparer=prepare_news_hpo_data,
    grid_runner=run_grid_search,
    optuna_runner=run_optuna_search,
    retrain_runner=retrain_best_configurations,
    comparison_builder=compare_search_algorithms,
    report_writer=write_lab3_reports,
) -> Lab3RunResult:
    """Run the complete Lab 3 flow from data preparation to saved reports."""

    resolved_config = config or Lab3ExperimentConfig()
    prepared_data: PreparedNewsHpoData = data_preparer(
        dataset_path=resolved_config.dataset_path,
        test_size=resolved_config.test_size,
        validation_size=resolved_config.validation_size,
        random_seed=resolved_config.random_seed,
        min_freq=resolved_config.min_freq,
    )
    grid_result: GridSearchResult = grid_runner(
        prepared_data,
        experiment_config=resolved_config,
    )
    optuna_result: OptunaSearchResult = optuna_runner(
        prepared_data,
        experiment_config=resolved_config,
    )
    grid_final, optuna_final = retrain_runner(
        prepared_data,
        grid_result,
        optuna_result,
        experiment_config=resolved_config,
    )
    comparison = comparison_builder(
        grid_result,
        optuna_result,
        grid_final_test_accuracy=grid_final.test_metrics.accuracy,
        optuna_final_test_accuracy=optuna_final.test_metrics.accuracy,
    )
    artifacts = report_writer(
        grid_result=grid_result,
        optuna_result=optuna_result,
        comparison=comparison,
        grid_final=grid_final,
        optuna_final=optuna_final,
    )
    return Lab3RunResult(
        grid_result=grid_result,
        optuna_result=optuna_result,
        grid_final=grid_final,
        optuna_final=optuna_final,
        comparison=comparison,
        artifacts=artifacts,
    )


def main() -> None:
    """Run the default Lab 3 experiment and print artifact locations."""

    result = run_lab3_experiment(Lab3ExperimentConfig())
    print(
        "GridSearch validation_accuracy:",
        round(result.grid_result.best_result.validation_metrics.accuracy, 4),
        "test_accuracy:",
        round(result.grid_final.test_metrics.accuracy, 4),
    )
    print(
        "Optuna validation_accuracy:",
        round(result.optuna_result.best_result.validation_metrics.accuracy, 4),
        "test_accuracy:",
        round(result.optuna_final.test_metrics.accuracy, 4),
    )
    print("Comparison:", result.artifacts.comparison_path)
    print("Summary:", result.artifacts.summary_path)


if __name__ == "__main__":
    main()

from __future__ import annotations

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.comparison import compare_search_algorithms
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult
from lab3_hyperparameter_optimization.config import TrialHyperparameters


def make_trial_result(
    *,
    accuracy: float,
    learning_rate: float,
    optimizer_name: str,
    activation_name: str,
    batch_size: int,
) -> TrialObjectiveResult:
    return TrialObjectiveResult(
        hyperparameters=TrialHyperparameters(
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            activation_name=activation_name,
            batch_size=batch_size,
        ),
        best_epoch=1,
        train_metrics=EpochMetrics(loss=0.5, accuracy=0.5),
        validation_metrics=EpochMetrics(loss=1.0 - accuracy, accuracy=accuracy),
        duration_seconds=0.02,
    )


def test_compare_search_algorithms_returns_validation_runtime_and_test_winners() -> None:
    grid_best = make_trial_result(
        accuracy=0.81,
        learning_rate=0.001,
        optimizer_name="Adam",
        activation_name="ReLU",
        batch_size=16,
    )
    optuna_best = make_trial_result(
        accuracy=0.83,
        learning_rate=0.01,
        optimizer_name="RMSprop",
        activation_name="ELU",
        batch_size=32,
    )
    grid_result = GridSearchResult(
        trial_results=(grid_best,),
        best_result=grid_best,
        search_time_seconds=12.0,
    )
    optuna_result = OptunaSearchResult(
        trial_results=(optuna_best,),
        best_result=optuna_best,
        best_trial_number=0,
        search_time_seconds=8.0,
    )

    comparison = compare_search_algorithms(
        grid_result,
        optuna_result,
        grid_final_test_accuracy=0.8,
        optuna_final_test_accuracy=0.78,
    )

    assert comparison.validation_winner == "Optuna"
    assert comparison.runtime_winner == "Optuna"
    assert comparison.final_test_winner == "GridSearch"
    assert comparison.grid_search.trial_count == 1
    assert comparison.optuna.best_params["activation"] == "ELU"

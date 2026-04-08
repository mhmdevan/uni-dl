from __future__ import annotations

from types import SimpleNamespace

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.grid_search import run_grid_search
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.search_space import SEARCH_SPACE


def test_run_grid_search_evaluates_all_combinations_and_picks_best_result() -> None:
    prepared_data = SimpleNamespace()
    call_log: list[tuple[str, str, int, float]] = []

    def fake_objective_runner(prepared_data, trial_hyperparameters, *, experiment_config):
        del prepared_data, experiment_config
        call_log.append(
            (
                trial_hyperparameters.optimizer_name,
                trial_hyperparameters.activation_name,
                trial_hyperparameters.batch_size,
                trial_hyperparameters.learning_rate,
            )
        )
        score = (
            (0.2 if trial_hyperparameters.optimizer_name == "Adam" else 0.0)
            + (0.1 if trial_hyperparameters.activation_name == "ELU" else 0.0)
            + (0.05 if trial_hyperparameters.batch_size == 32 else 0.0)
            + (0.03 if trial_hyperparameters.learning_rate == 0.01 else 0.0)
        )
        return TrialObjectiveResult(
            hyperparameters=trial_hyperparameters,
            best_epoch=1,
            train_metrics=EpochMetrics(loss=0.5, accuracy=0.5),
            validation_metrics=EpochMetrics(loss=1.0 - score, accuracy=score),
            duration_seconds=0.01,
        )

    result = run_grid_search(
        prepared_data,
        search_space=SEARCH_SPACE,
        objective_runner=fake_objective_runner,
    )

    assert len(call_log) == 36
    assert len(result.trial_results) == 36
    assert result.best_params == {
        "lr": 0.01,
        "optimizer": "Adam",
        "activation": "ELU",
        "batch_size": 32,
    }
    assert result.search_time_seconds >= 0.0

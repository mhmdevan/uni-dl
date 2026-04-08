from __future__ import annotations

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import run_optuna_search
from lab3_hyperparameter_optimization.search_space import SEARCH_SPACE


class FakeTrial:
    def __init__(self, number: int, planned_params: dict[str, float | int | str]) -> None:
        self.number = number
        self._planned_params = planned_params
        self.user_attrs: dict[str, float] = {}

    def suggest_categorical(self, name: str, choices: list[float | int | str]):
        value = self._planned_params[name]
        assert value in choices
        return value

    def set_user_attr(self, name: str, value: float) -> None:
        self.user_attrs[name] = value


class FakeStudy:
    def __init__(self, planned_trials: list[dict[str, float | int | str]]) -> None:
        self._planned_trials = planned_trials
        self.trials: list[FakeTrial] = []
        self.best_trial: FakeTrial | None = None

    def optimize(self, objective, n_trials: int) -> None:
        for trial_number in range(n_trials):
            trial = FakeTrial(trial_number, self._planned_trials[trial_number])
            trial.value = objective(trial)
            self.trials.append(trial)
        self.best_trial = max(self.trials, key=lambda trial: trial.value)


def test_run_optuna_search_uses_shared_objective_and_selects_best_trial() -> None:
    planned_trials = [
        {"lr": 0.001, "optimizer": "SGD", "activation": "ReLU", "batch_size": 16},
        {"lr": 0.01, "optimizer": "Adam", "activation": "ELU", "batch_size": 32},
        {"lr": 0.001, "optimizer": "RMSprop", "activation": "LeakyReLU", "batch_size": 16},
    ]

    def fake_study_factory(*, direction: str):
        assert direction == "maximize"
        return FakeStudy(planned_trials)

    def fake_objective_evaluator(prepared_data, trial_hyperparameters, *, experiment_config):
        del prepared_data, experiment_config
        accuracy = (
            (0.3 if trial_hyperparameters.optimizer_name == "Adam" else 0.0)
            + (0.2 if trial_hyperparameters.activation_name == "ELU" else 0.0)
            + (0.1 if trial_hyperparameters.batch_size == 32 else 0.0)
            + (0.05 if trial_hyperparameters.learning_rate == 0.01 else 0.0)
        )
        return TrialObjectiveResult(
            hyperparameters=trial_hyperparameters,
            best_epoch=1,
            train_metrics=EpochMetrics(loss=0.4, accuracy=0.6),
            validation_metrics=EpochMetrics(loss=1.0 - accuracy, accuracy=accuracy),
            duration_seconds=0.01,
        )

    result = run_optuna_search(
        prepared_data=object(),
        search_space=SEARCH_SPACE,
        n_trials=3,
        objective_evaluator=fake_objective_evaluator,
        study_factory=fake_study_factory,
    )

    assert len(result.trial_results) == 3
    assert result.best_trial_number == 1
    assert result.best_params == planned_trials[1]
    assert result.search_time_seconds >= 0.0

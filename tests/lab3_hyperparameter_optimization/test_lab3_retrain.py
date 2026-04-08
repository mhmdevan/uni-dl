from __future__ import annotations

from pathlib import Path

from lab1_news_classification.training import EpochMetrics
from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig, TrialHyperparameters
from lab3_hyperparameter_optimization.data import prepare_news_hpo_data
from lab3_hyperparameter_optimization.grid_search import GridSearchResult
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult
from lab3_hyperparameter_optimization.retrain import (
    retrain_best_configuration,
    retrain_best_configurations,
)


class FakeVocab:
    def __call__(self, tokens: list[str]) -> list[int]:
        return [max(1, len(token) % 7) for token in tokens]

    def __len__(self) -> int:
        return 64


def write_news_dataset(path: Path) -> None:
    rows = ["category;content"]
    for label in ("IT", "business", "crime", "sport"):
        for index in range(6):
            rows.append(f"{label};{label} retrain sample {index}")
    path.write_text("\n".join(rows), encoding="utf-8")


def make_trial_result(hyperparameters: TrialHyperparameters) -> TrialObjectiveResult:
    return TrialObjectiveResult(
        hyperparameters=hyperparameters,
        best_epoch=1,
        train_metrics=EpochMetrics(loss=0.5, accuracy=0.5),
        validation_metrics=EpochMetrics(loss=0.4, accuracy=0.6),
        duration_seconds=0.01,
    )


def test_retrain_best_configuration_saves_checkpoint_and_returns_test_metrics(tmp_path: Path) -> None:
    dataset_path = tmp_path / "ag_news.csv"
    checkpoint_path = tmp_path / "grid_best.pt"
    write_news_dataset(dataset_path)
    prepared_data = prepare_news_hpo_data(
        dataset_path,
        test_size=0.25,
        validation_size=0.25,
        random_seed=42,
        tokenizer=lambda text: text.lower().split(),
        vocab_builder=lambda texts, *, tokenizer, min_freq: FakeVocab(),
    )

    result = retrain_best_configuration(
        prepared_data,
        algorithm_name="GridSearch",
        hyperparameters=TrialHyperparameters(
            learning_rate=0.01,
            optimizer_name="Adam",
            activation_name="ReLU",
            batch_size=4,
        ),
        checkpoint_path=checkpoint_path,
        experiment_config=Lab3ExperimentConfig(
            dataset_path=dataset_path,
            final_train_epochs=2,
        ),
        vocab_builder=lambda texts, *, tokenizer, min_freq: FakeVocab(),
    )

    assert checkpoint_path.exists()
    assert result.epochs == 2
    assert 0.0 <= result.test_metrics.accuracy <= 1.0


def test_retrain_best_configurations_retrains_grid_and_optuna_winners(tmp_path: Path) -> None:
    dataset_path = tmp_path / "ag_news.csv"
    write_news_dataset(dataset_path)
    prepared_data = prepare_news_hpo_data(
        dataset_path,
        test_size=0.25,
        validation_size=0.25,
        random_seed=42,
        tokenizer=lambda text: text.lower().split(),
        vocab_builder=lambda texts, *, tokenizer, min_freq: FakeVocab(),
    )
    grid_hyperparameters = TrialHyperparameters(
        learning_rate=0.01,
        optimizer_name="Adam",
        activation_name="ELU",
        batch_size=4,
    )
    optuna_hyperparameters = TrialHyperparameters(
        learning_rate=0.001,
        optimizer_name="RMSprop",
        activation_name="LeakyReLU",
        batch_size=4,
    )

    grid_result = GridSearchResult(
        trial_results=(make_trial_result(grid_hyperparameters),),
        best_result=make_trial_result(grid_hyperparameters),
        search_time_seconds=1.0,
    )
    optuna_result = OptunaSearchResult(
        trial_results=(make_trial_result(optuna_hyperparameters),),
        best_result=make_trial_result(optuna_hyperparameters),
        best_trial_number=0,
        search_time_seconds=0.8,
    )

    grid_final, optuna_final = retrain_best_configurations(
        prepared_data,
        grid_result,
        optuna_result,
        experiment_config=Lab3ExperimentConfig(
            dataset_path=dataset_path,
            final_train_epochs=1,
        ),
        grid_checkpoint_path=tmp_path / "grid.pt",
        optuna_checkpoint_path=tmp_path / "optuna.pt",
        vocab_builder=lambda texts, *, tokenizer, min_freq: FakeVocab(),
    )

    assert grid_final.algorithm_name == "GridSearch"
    assert optuna_final.algorithm_name == "Optuna"
    assert grid_final.checkpoint_path.exists()
    assert optuna_final.checkpoint_path.exists()

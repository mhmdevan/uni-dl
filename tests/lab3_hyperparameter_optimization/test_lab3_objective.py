from __future__ import annotations

from pathlib import Path

from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig, TrialHyperparameters
from lab3_hyperparameter_optimization.data import prepare_news_hpo_data
from lab3_hyperparameter_optimization.objective import evaluate_trial_objective


class FakeVocab:
    def __call__(self, tokens: list[str]) -> list[int]:
        return [len(token) for token in tokens]

    def __len__(self) -> int:
        return 64


def write_news_dataset(path: Path) -> None:
    rows = ["category;content"]
    for label in ("IT", "business", "crime", "sport"):
        for index in range(6):
            rows.append(f"{label};{label} objective sample {index}")
    path.write_text("\n".join(rows), encoding="utf-8")


def test_evaluate_trial_objective_returns_best_validation_result(tmp_path: Path) -> None:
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
    trial_hyperparameters = TrialHyperparameters(
        learning_rate=0.01,
        optimizer_name="SGD",
        activation_name="ReLU",
        batch_size=4,
    )

    result = evaluate_trial_objective(
        prepared_data,
        trial_hyperparameters,
        experiment_config=Lab3ExperimentConfig(
            dataset_path=dataset_path,
            trial_epochs=2,
        ),
    )

    assert result.best_epoch in {1, 2}
    assert 0.0 <= result.objective_score <= 1.0
    assert result.duration_seconds >= 0.0
    assert result.search_params["optimizer"] == "SGD"
    assert result.search_params["batch_size"] == 4


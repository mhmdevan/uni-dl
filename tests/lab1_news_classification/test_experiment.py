from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pytest
import torch

from lab1_news_classification.evaluate import evaluate_checkpoint_on_test_set, load_checkpoint
from lab1_news_classification.experiment import (
    ExperimentConfig,
    HyperparameterCandidate,
    build_metrics_report,
    run_experiment,
)
from lab1_news_classification.training import EpochMetrics


class FakeVocab:
    def __init__(self) -> None:
        self._token_to_id = {
            "<unk>": 0,
            "tech": 1,
            "market": 2,
            "police": 3,
            "match": 4,
        }

    def __call__(self, tokens: Iterable[str]) -> list[int]:
        return [self._token_to_id.get(token, 0) for token in tokens]

    def __len__(self) -> int:
        return len(self._token_to_id)


def write_small_news_dataset(path: Path) -> Path:
    rows = ["category;content"]
    examples = {
        "IT": "tech tech",
        "business": "market market",
        "crime": "police police",
        "sport": "match match",
    }
    for _ in range(4):
        for label, text in examples.items():
            rows.append(f"{label};{text}")
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def patch_text_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = lambda text: text.lower().split()
    monkeypatch.setattr(
        "lab1_news_classification.experiment.create_basic_english_tokenizer",
        lambda: tokenizer,
    )
    monkeypatch.setattr(
        "lab1_news_classification.experiment.build_vocabulary",
        lambda data_train, tokenizer, min_freq: FakeVocab(),
    )
    monkeypatch.setattr(
        "lab1_news_classification.evaluate.create_basic_english_tokenizer",
        lambda: tokenizer,
    )


def test_run_experiment_writes_metrics_and_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_text_pipeline(monkeypatch)
    dataset_path = write_small_news_dataset(tmp_path / "news.csv")
    metrics_path = tmp_path / "reports" / "metrics.json"
    checkpoint_path = tmp_path / "models" / "best.pt"

    result = run_experiment(
        config=ExperimentConfig(
            dataset_path=dataset_path,
            metrics_path=metrics_path,
            checkpoint_path=checkpoint_path,
            epochs=1,
            test_size=0.25,
            validation_size=0.25,
            early_stopping_patience=2,
        ),
        candidates=[
            HyperparameterCandidate(
                embedding_dim=8,
                hidden_dim=6,
                dropout=0.0,
                learning_rate=0.01,
                batch_size=4,
                min_freq=1,
            )
        ],
    )

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert result.metrics_path == metrics_path
    assert result.checkpoint_path == checkpoint_path
    assert metrics_path.exists()
    assert checkpoint_path.exists()
    assert metrics["split_sizes"] == {"train": 8, "validation": 4, "test": 4}
    assert 0 <= metrics["validation"]["accuracy"] <= 1
    assert 0 <= metrics["test"]["accuracy"] <= 1


def test_evaluate_checkpoint_on_test_set_loads_saved_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_text_pipeline(monkeypatch)
    dataset_path = write_small_news_dataset(tmp_path / "news.csv")
    checkpoint_path = tmp_path / "models" / "best.pt"

    run_experiment(
        config=ExperimentConfig(
            dataset_path=dataset_path,
            metrics_path=tmp_path / "metrics.json",
            checkpoint_path=checkpoint_path,
            epochs=1,
            test_size=0.25,
            validation_size=0.25,
        ),
        candidates=[
            HyperparameterCandidate(
                embedding_dim=8,
                hidden_dim=6,
                dropout=0.0,
                learning_rate=0.01,
                batch_size=4,
            )
        ],
    )

    metrics = evaluate_checkpoint_on_test_set(
        checkpoint_path=checkpoint_path,
        dataset_path=dataset_path,
        batch_size=4,
        test_size=0.25,
        validation_size=0.25,
    )

    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1


def test_load_checkpoint_rejects_invalid_checkpoint(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "invalid.pt"
    torch.save({"model_state_dict": {}}, checkpoint_path)

    with pytest.raises(ValueError, match="model_config"):
        load_checkpoint(checkpoint_path)


def test_build_metrics_report_serializes_core_fields() -> None:
    report = build_metrics_report(
        config=ExperimentConfig(dataset_path=Path("news.csv")),
        data_split_sizes={"train": 8, "validation": 4, "test": 4},
        best_candidate_index=0,
        best_candidate=HyperparameterCandidate(dropout=0.0),
        best_epoch=1,
        validation_metrics=EpochMetrics(loss=0.5, accuracy=0.75),
        test_metrics=EpochMetrics(loss=0.4, accuracy=0.8),
        history=[],
    )

    assert report["dataset_path"] == "news.csv"
    assert report["best_epoch"] == 1
    assert report["validation"] == {"loss": 0.5, "accuracy": 0.75}
    assert report["test"] == {"loss": 0.4, "accuracy": 0.8}

"""End-to-end experiment pipeline for Lab 1."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from lab1_news_classification.config import (
    BATCH_SIZE,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_METRICS_PATH,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    LABEL_TO_ID,
    LEARNING_RATE,
    MIN_FREQ,
    NUM_CLASSES,
    NUM_EPOCHS,
    RANDOM_SEED,
    TEXT_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from lab1_news_classification.data import encode_labels, load_news_dataset, split_news_dataframe
from lab1_news_classification.dataset import NewsDataset, create_news_dataloader
from lab1_news_classification.model import NewsClassifier, NewsClassifierConfig
from lab1_news_classification.text import build_vocabulary, create_basic_english_tokenizer
from lab1_news_classification.training import EpochMetrics, evaluate, set_random_seed, train_one_epoch


@dataclass(frozen=True)
class HyperparameterCandidate:
    """A trainable model configuration used during parameter selection."""

    embedding_dim: int = EMBEDDING_DIM
    hidden_dim: int = HIDDEN_DIM
    dropout: float = DROPOUT
    learning_rate: float = LEARNING_RATE
    batch_size: int = BATCH_SIZE
    min_freq: int = MIN_FREQ


@dataclass(frozen=True)
class ExperimentConfig:
    """Runtime configuration for the full Lab 1 experiment."""

    dataset_path: Path = DEFAULT_DATASET_PATH
    metrics_path: Path = DEFAULT_METRICS_PATH
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    epochs: int = NUM_EPOCHS
    test_size: float = TEST_SIZE
    validation_size: float = VALIDATION_SIZE
    random_seed: int = RANDOM_SEED
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    device: str = "cpu"


@dataclass(frozen=True)
class ExperimentResult:
    """Final outcome of model selection and test evaluation."""

    best_candidate_index: int
    best_epoch: int
    validation_metrics: EpochMetrics
    test_metrics: EpochMetrics
    metrics_path: Path
    checkpoint_path: Path


DEFAULT_HYPERPARAMETER_CANDIDATES: tuple[HyperparameterCandidate, ...] = (
    HyperparameterCandidate(),
    HyperparameterCandidate(
        embedding_dim=256,
        hidden_dim=256,
        dropout=0.3,
        learning_rate=5e-4,
        batch_size=64,
        min_freq=1,
    ),
    HyperparameterCandidate(
        embedding_dim=128,
        hidden_dim=256,
        dropout=0.2,
        learning_rate=1e-3,
        batch_size=128,
        min_freq=2,
    ),
)


def run_experiment(
    config: ExperimentConfig | None = None,
    candidates: Sequence[HyperparameterCandidate] = DEFAULT_HYPERPARAMETER_CANDIDATES,
) -> ExperimentResult:
    """Train candidates, select the best validation model, and evaluate on test data."""

    resolved_config = config or ExperimentConfig()
    if not candidates:
        raise ValueError("At least one hyperparameter candidate is required")

    set_random_seed(resolved_config.random_seed)
    ensure_parent_directory(resolved_config.metrics_path)
    ensure_parent_directory(resolved_config.checkpoint_path)

    dataframe = encode_labels(load_news_dataset(resolved_config.dataset_path))
    data_split = split_news_dataframe(
        dataframe,
        test_size=resolved_config.test_size,
        validation_size=resolved_config.validation_size,
        random_state=resolved_config.random_seed,
    )
    tokenizer = create_basic_english_tokenizer()
    criterion = nn.CrossEntropyLoss()

    best_state: dict[str, Any] | None = None
    run_history: list[dict[str, Any]] = []

    for candidate_index, candidate in enumerate(candidates):
        vocab = build_vocabulary(
            data_split.train[TEXT_COLUMN],
            tokenizer=tokenizer,
            min_freq=candidate.min_freq,
        )
        train_loader = create_news_dataloader(
            NewsDataset(data_split.train, tokenizer, vocab),
            batch_size=candidate.batch_size,
            shuffle=True,
        )
        validation_loader = create_news_dataloader(
            NewsDataset(data_split.validation, tokenizer, vocab),
            batch_size=candidate.batch_size,
            shuffle=False,
        )
        model = NewsClassifier(
            NewsClassifierConfig(
                vocab_size=len(vocab),
                num_classes=NUM_CLASSES,
                embedding_dim=candidate.embedding_dim,
                hidden_dim=candidate.hidden_dim,
                dropout=candidate.dropout,
            )
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=candidate.learning_rate)

        candidate_best_accuracy = -1.0
        epochs_without_improvement = 0

        for epoch in range(1, resolved_config.epochs + 1):
            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device=resolved_config.device,
            )
            validation_metrics = evaluate(
                model,
                validation_loader,
                criterion,
                device=resolved_config.device,
            )
            history_entry = build_history_entry(
                candidate_index=candidate_index,
                epoch=epoch,
                candidate=candidate,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
            )
            run_history.append(history_entry)

            if validation_metrics.accuracy > candidate_best_accuracy:
                candidate_best_accuracy = validation_metrics.accuracy
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if is_better_validation_score(best_state, validation_metrics):
                best_state = {
                    "candidate_index": candidate_index,
                    "candidate": candidate,
                    "epoch": epoch,
                    "model": model,
                    "vocab": vocab,
                    "validation_metrics": validation_metrics,
                    "history": list(run_history),
                }
                save_checkpoint(
                    checkpoint_path=resolved_config.checkpoint_path,
                    model=model,
                    model_config=NewsClassifierConfig(
                        vocab_size=len(vocab),
                        num_classes=NUM_CLASSES,
                        embedding_dim=candidate.embedding_dim,
                        hidden_dim=candidate.hidden_dim,
                        dropout=candidate.dropout,
                    ),
                    vocab=vocab,
                    candidate=candidate,
                    epoch=epoch,
                    validation_metrics=validation_metrics,
                    label_to_id=LABEL_TO_ID,
                )

            if epochs_without_improvement >= resolved_config.early_stopping_patience:
                break

    if best_state is None:
        raise RuntimeError("No model was trained")

    best_candidate = best_state["candidate"]
    best_vocab = best_state["vocab"]
    best_model = best_state["model"]
    test_loader = create_news_dataloader(
        NewsDataset(data_split.test, tokenizer, best_vocab),
        batch_size=best_candidate.batch_size,
        shuffle=False,
    )
    test_metrics = evaluate(
        best_model,
        test_loader,
        criterion,
        device=resolved_config.device,
    )

    report = build_metrics_report(
        config=resolved_config,
        data_split_sizes={
            "train": len(data_split.train),
            "validation": len(data_split.validation),
            "test": len(data_split.test),
        },
        best_candidate_index=best_state["candidate_index"],
        best_candidate=best_candidate,
        best_epoch=best_state["epoch"],
        validation_metrics=best_state["validation_metrics"],
        test_metrics=test_metrics,
        history=run_history,
    )
    write_json(resolved_config.metrics_path, report)

    return ExperimentResult(
        best_candidate_index=best_state["candidate_index"],
        best_epoch=best_state["epoch"],
        validation_metrics=best_state["validation_metrics"],
        test_metrics=test_metrics,
        metrics_path=resolved_config.metrics_path,
        checkpoint_path=resolved_config.checkpoint_path,
    )


def build_history_entry(
    candidate_index: int,
    epoch: int,
    candidate: HyperparameterCandidate,
    train_metrics: EpochMetrics,
    validation_metrics: EpochMetrics,
) -> dict[str, Any]:
    """Serialize one training epoch for JSON reporting."""

    return {
        "candidate_index": candidate_index,
        "epoch": epoch,
        "candidate": asdict(candidate),
        "train": asdict(train_metrics),
        "validation": asdict(validation_metrics),
    }


def is_better_validation_score(
    best_state: dict[str, Any] | None,
    validation_metrics: EpochMetrics,
) -> bool:
    """Return true when the current validation score should replace the best state."""

    if best_state is None:
        return True

    best_metrics: EpochMetrics = best_state["validation_metrics"]
    return validation_metrics.accuracy > best_metrics.accuracy


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    model_config: NewsClassifierConfig,
    vocab: Any,
    candidate: HyperparameterCandidate,
    epoch: int,
    validation_metrics: EpochMetrics,
    label_to_id: dict[str, int],
) -> None:
    """Persist the best model and preprocessing artifacts."""

    ensure_parent_directory(checkpoint_path)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "vocab": vocab,
            "candidate": asdict(candidate),
            "epoch": epoch,
            "validation_metrics": asdict(validation_metrics),
            "label_to_id": label_to_id,
        },
        checkpoint_path,
    )


def build_metrics_report(
    config: ExperimentConfig,
    data_split_sizes: dict[str, int],
    best_candidate_index: int,
    best_candidate: HyperparameterCandidate,
    best_epoch: int,
    validation_metrics: EpochMetrics,
    test_metrics: EpochMetrics,
    history: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build the final JSON report for the lab submission."""

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(config.dataset_path),
        "checkpoint_path": str(config.checkpoint_path),
        "label_to_id": LABEL_TO_ID,
        "split_sizes": data_split_sizes,
        "best_candidate_index": best_candidate_index,
        "best_candidate": asdict(best_candidate),
        "best_epoch": best_epoch,
        "validation": asdict(validation_metrics),
        "test": asdict(test_metrics),
        "history": list(history),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting."""

    ensure_parent_directory(path)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def ensure_parent_directory(path: Path) -> None:
    """Create the parent directory for an output file."""

    path.parent.mkdir(parents=True, exist_ok=True)

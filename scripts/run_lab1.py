"""Run Lab 1 with a time-bounded configuration that still exercises the full pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab1_news_classification.experiment import (
    ExperimentConfig,
    HyperparameterCandidate,
    run_experiment,
)


def main() -> None:
    start = time.time()
    config = ExperimentConfig(
        epochs=3,
        early_stopping_patience=2,
    )
    candidates = (
        HyperparameterCandidate(
            embedding_dim=128,
            hidden_dim=128,
            dropout=0.2,
            learning_rate=1e-3,
            batch_size=64,
            min_freq=1,
        ),
        HyperparameterCandidate(
            embedding_dim=256,
            hidden_dim=256,
            dropout=0.3,
            learning_rate=5e-4,
            batch_size=64,
            min_freq=2,
        ),
    )
    result = run_experiment(config, candidates=candidates)
    elapsed = time.time() - start
    print(
        f"[lab1] best_candidate_index={result.best_candidate_index} "
        f"best_epoch={result.best_epoch} "
        f"val_acc={result.validation_metrics.accuracy:.4f} "
        f"test_acc={result.test_metrics.accuracy:.4f} "
        f"elapsed={elapsed:.1f}s"
    )
    print(f"[lab1] metrics -> {result.metrics_path}")
    print(f"[lab1] checkpoint -> {result.checkpoint_path}")


if __name__ == "__main__":
    main()

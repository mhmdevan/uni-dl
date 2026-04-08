"""Command-line entrypoint for the full Lab 1 experiment."""

from __future__ import annotations

from lab1_news_classification.experiment import ExperimentConfig, run_experiment


def main() -> None:
    """Run the default experiment and print final metrics."""

    result = run_experiment(ExperimentConfig())
    print(
        "Best candidate:",
        result.best_candidate_index,
        "epoch:",
        result.best_epoch,
        "validation_accuracy:",
        round(result.validation_metrics.accuracy, 4),
        "test_accuracy:",
        round(result.test_metrics.accuracy, 4),
    )
    print("Metrics:", result.metrics_path)
    print("Checkpoint:", result.checkpoint_path)


if __name__ == "__main__":
    main()

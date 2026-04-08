"""Command-line entrypoint for the full Lab 2 experiment."""

from __future__ import annotations

import sys

from lab2_image_recognition.experiment import Lab2ExperimentConfig, run_lab2_experiment


def main() -> None:
    """Run the Lab 2 experiment for the selected dataset."""

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m lab2_image_recognition.train <dataset_name>")

    dataset_name = sys.argv[1]
    result = run_lab2_experiment(Lab2ExperimentConfig(dataset_name=dataset_name))
    print(
        "Best model:",
        result.best_model_name,
        "linear_test_accuracy:",
        round(result.linear_final_metrics.accuracy, 4),
        "resnet_test_accuracy:",
        round(result.resnet_final_metrics.accuracy, 4),
    )
    print("Metrics:", result.metrics_path)
    print("Predictions:", result.predictions_path)


if __name__ == "__main__":
    main()

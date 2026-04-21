"""Run Lab 2 with a time-bounded configuration on the MNIST-PNG dataset.

Full MNIST at 244x244 through ResNet18 on CPU is impractical, so we subsample
the stratified train/test splits but still exercise the full pipeline: linear
vs ResNet training, checkpoint persistence, metrics JSON, and the prediction
visualization grid.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collections import defaultdict

from lab2_image_recognition.data import (
    Lab2DataSplit,
    discover_lab2_dataset,
    split_lab2_dataset,
)
from lab2_image_recognition.experiment import Lab2ExperimentConfig, run_lab2_experiment
from lab2_image_recognition import experiment as lab2_experiment_module


TRAIN_PER_CLASS = 400
TEST_PER_CLASS = 80


def stratified_sample(samples, per_class: int, seed: int):
    grouped: dict[int, list] = defaultdict(list)
    for sample in samples:
        grouped[sample.label_id].append(sample)
    rng = random.Random(seed)
    sampled = []
    for label_id in sorted(grouped):
        items = grouped[label_id]
        rng.shuffle(items)
        sampled.extend(items[:per_class])
    rng.shuffle(sampled)
    return tuple(sampled)


def build_reduced_split(dataset_name: str, seed: int) -> Lab2DataSplit:
    discovered = discover_lab2_dataset(dataset_name)
    original = split_lab2_dataset(discovered, random_state=seed)
    reduced_train = stratified_sample(original.train_samples, TRAIN_PER_CLASS, seed)
    reduced_test = stratified_sample(original.test_samples, TEST_PER_CLASS, seed + 1)
    return Lab2DataSplit(
        config=original.config,
        train_samples=reduced_train,
        test_samples=reduced_test,
        class_to_id=original.class_to_id,
        id_to_class=original.id_to_class,
        used_predefined_test_split=original.used_predefined_test_split,
    )


def main() -> None:
    dataset_name = "mnist_png"
    config = Lab2ExperimentConfig(
        dataset_name=dataset_name,
        epochs=3,
        batch_size=32,
        resnet_use_pretrained=False,
    )

    original_split_fn = lab2_experiment_module.split_lab2_dataset
    original_discover_fn = lab2_experiment_module.discover_lab2_dataset

    def patched_discover(name):
        return original_discover_fn(name)

    def patched_split(_discovered, test_size=None, random_state=None):
        return build_reduced_split(dataset_name, seed=config.random_seed)

    lab2_experiment_module.discover_lab2_dataset = patched_discover
    lab2_experiment_module.split_lab2_dataset = patched_split

    start = time.time()
    try:
        result = run_lab2_experiment(config)
    finally:
        lab2_experiment_module.discover_lab2_dataset = original_discover_fn
        lab2_experiment_module.split_lab2_dataset = original_split_fn

    elapsed = time.time() - start
    print(
        f"[lab2] best={result.best_model_name} "
        f"linear_test_acc={result.linear_final_metrics.accuracy:.4f} "
        f"resnet_test_acc={result.resnet_final_metrics.accuracy:.4f} "
        f"elapsed={elapsed:.1f}s"
    )
    print(f"[lab2] metrics -> {result.metrics_path}")
    print(f"[lab2] predictions -> {result.predictions_path}")
    print(f"[lab2] linear checkpoint -> {result.linear_checkpoint_path}")
    print(f"[lab2] resnet checkpoint -> {result.resnet_checkpoint_path}")


if __name__ == "__main__":
    main()

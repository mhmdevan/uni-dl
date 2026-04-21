"""Run Lab 3 with time-bounded settings.

Full AG News × 36 grid trials + 36 Optuna trials is impractical on CPU, so we
subsample the dataframe before splitting while still exercising the full HPO
pipeline (grid search, Optuna study, retrain, comparison report).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab1_news_classification.data import encode_labels, load_news_dataset, split_news_dataframe
from lab1_news_classification.dataset import NewsDataset
from lab1_news_classification.text import build_vocabulary, create_basic_english_tokenizer
from lab3_hyperparameter_optimization.config import Lab3ExperimentConfig
from lab3_hyperparameter_optimization.data import PreparedNewsHpoData
from lab3_hyperparameter_optimization.run import run_lab3_experiment


SAMPLE_ROWS_PER_CLASS = 1500


def stratified_subsample(dataframe, per_class: int, seed: int):
    return (
        dataframe.groupby("label", group_keys=False)
        .apply(lambda group: group.sample(n=min(per_class, len(group)), random_state=seed))
        .reset_index(drop=True)
    )


def prepare_small_data(
    dataset_path,
    *,
    test_size,
    validation_size,
    random_seed,
    min_freq,
):
    dataframe = encode_labels(load_news_dataset(dataset_path))
    small_df = stratified_subsample(dataframe, SAMPLE_ROWS_PER_CLASS, random_seed)
    data_split = split_news_dataframe(
        small_df,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_seed,
    )
    tokenizer = create_basic_english_tokenizer()
    vocab = build_vocabulary(
        data_split.train["content"],
        tokenizer=tokenizer,
        min_freq=min_freq,
    )
    return PreparedNewsHpoData(
        data_split=data_split,
        tokenizer=tokenizer,
        vocab=vocab,
        train_dataset=NewsDataset(data_split.train, tokenizer, vocab),
        validation_dataset=NewsDataset(data_split.validation, tokenizer, vocab),
        test_dataset=NewsDataset(data_split.test, tokenizer, vocab),
    )


def main() -> None:
    config = Lab3ExperimentConfig(
        trial_epochs=2,
        final_train_epochs=3,
    )

    start = time.time()
    result = run_lab3_experiment(config, data_preparer=prepare_small_data)
    elapsed = time.time() - start
    print(
        f"[lab3] grid_val_acc={result.grid_result.best_result.validation_metrics.accuracy:.4f} "
        f"grid_test_acc={result.grid_final.test_metrics.accuracy:.4f} "
        f"optuna_val_acc={result.optuna_result.best_result.validation_metrics.accuracy:.4f} "
        f"optuna_test_acc={result.optuna_final.test_metrics.accuracy:.4f} "
        f"elapsed={elapsed:.1f}s"
    )
    print(f"[lab3] grid results -> {result.artifacts.grid_results_path}")
    print(f"[lab3] optuna results -> {result.artifacts.optuna_results_path}")
    print(f"[lab3] comparison -> {result.artifacts.comparison_path}")
    print(f"[lab3] summary -> {result.artifacts.summary_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import pytest

from lab3_hyperparameter_optimization.config import (
    LAB3_OBJECTIVE_METRIC,
    LAB3_RECOMMENDED_BASE_MODEL,
    Lab3ExperimentConfig,
    TrialHyperparameters,
)


def test_lab3_experiment_config_defaults_to_lab1_news_classifier() -> None:
    config = Lab3ExperimentConfig()

    assert config.base_model_key == LAB3_RECOMMENDED_BASE_MODEL
    assert config.objective_metric == LAB3_OBJECTIVE_METRIC


def test_trial_hyperparameters_reject_invalid_values() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        TrialHyperparameters(
            learning_rate=0,
            optimizer_name="Adam",
            activation_name="ReLU",
            batch_size=16,
        )

    with pytest.raises(ValueError, match="optimizer_name"):
        TrialHyperparameters(
            learning_rate=0.001,
            optimizer_name="AdamW",
            activation_name="ReLU",
            batch_size=16,
        )

    with pytest.raises(ValueError, match="activation_name"):
        TrialHyperparameters(
            learning_rate=0.001,
            optimizer_name="Adam",
            activation_name="GELU",
            batch_size=16,
        )

    with pytest.raises(ValueError, match="batch_size"):
        TrialHyperparameters(
            learning_rate=0.001,
            optimizer_name="Adam",
            activation_name="ReLU",
            batch_size=0,
        )


def test_lab3_experiment_config_rejects_invalid_trial_runtime_settings() -> None:
    with pytest.raises(ValueError, match="trial_epochs"):
        Lab3ExperimentConfig(trial_epochs=0)

    with pytest.raises(ValueError, match="final_train_epochs"):
        Lab3ExperimentConfig(final_train_epochs=0)

    with pytest.raises(ValueError, match="min_freq"):
        Lab3ExperimentConfig(min_freq=0)

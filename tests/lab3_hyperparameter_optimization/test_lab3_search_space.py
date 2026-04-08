from __future__ import annotations

import pytest

from lab3_hyperparameter_optimization.config import TrialHyperparameters
from lab3_hyperparameter_optimization.search_space import (
    SEARCH_SPACE,
    get_search_space_size,
    iter_search_space,
    search_params_to_trial_hyperparameters,
    trial_hyperparameters_to_search_params,
    validate_search_space,
)


def test_search_space_contains_expected_number_of_combinations() -> None:
    combinations = list(iter_search_space())

    assert get_search_space_size() == 36
    assert len(combinations) == 36
    assert combinations[0].keys() == SEARCH_SPACE.keys()


def test_search_params_round_trip_to_trial_hyperparameters() -> None:
    search_params = {
        "lr": 0.01,
        "optimizer": "RMSprop",
        "activation": "LeakyReLU",
        "batch_size": 32,
    }

    trial = search_params_to_trial_hyperparameters(search_params)

    assert trial == TrialHyperparameters(
        learning_rate=0.01,
        optimizer_name="RMSprop",
        activation_name="LeakyReLU",
        batch_size=32,
    )
    assert trial_hyperparameters_to_search_params(trial) == search_params


def test_validate_search_space_rejects_wrong_keys() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        validate_search_space(
            {
                "lr": [0.001],
                "optimizer": ["Adam"],
                "activation": ["ReLU"],
            }
        )

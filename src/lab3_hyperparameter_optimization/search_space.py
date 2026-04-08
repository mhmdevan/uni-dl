"""Shared hyperparameter search space definitions for Lab 3."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from sklearn.model_selection import ParameterGrid

from lab3_hyperparameter_optimization.config import TrialHyperparameters

SEARCH_SPACE = {
    "lr": [0.001, 0.01],
    "optimizer": ["SGD", "Adam", "RMSprop"],
    "activation": ["ReLU", "LeakyReLU", "ELU"],
    "batch_size": [16, 32],
}

REQUIRED_SEARCH_SPACE_KEYS = frozenset(SEARCH_SPACE.keys())


def validate_search_space(search_space: Mapping[str, Sequence[Any]]) -> None:
    """Validate that a search space has the exact structure expected by the lab."""

    missing_keys = REQUIRED_SEARCH_SPACE_KEYS - set(search_space)
    extra_keys = set(search_space) - REQUIRED_SEARCH_SPACE_KEYS
    if missing_keys or extra_keys:
        details: list[str] = []
        if missing_keys:
            details.append(f"missing keys: {', '.join(sorted(missing_keys))}")
        if extra_keys:
            details.append(f"unexpected keys: {', '.join(sorted(extra_keys))}")
        raise ValueError(f"Invalid search space; {'; '.join(details)}")

    for key, values in search_space.items():
        if not values:
            raise ValueError(f"Search space values for {key} must not be empty")


def iter_search_space(search_space: Mapping[str, Sequence[Any]] = SEARCH_SPACE) -> Iterator[dict[str, Any]]:
    """Yield each hyperparameter combination exactly once."""

    validate_search_space(search_space)
    yield from ParameterGrid(dict(search_space))


def get_search_space_size(search_space: Mapping[str, Sequence[Any]] = SEARCH_SPACE) -> int:
    """Return the number of parameter combinations in the shared search space."""

    return sum(1 for _ in iter_search_space(search_space))


def search_params_to_trial_hyperparameters(search_params: Mapping[str, Any]) -> TrialHyperparameters:
    """Translate notebook-style parameter names to the internal runtime dataclass."""

    expected_keys = REQUIRED_SEARCH_SPACE_KEYS
    received_keys = set(search_params)
    if received_keys != expected_keys:
        missing_keys = expected_keys - received_keys
        extra_keys = received_keys - expected_keys
        details: list[str] = []
        if missing_keys:
            details.append(f"missing keys: {', '.join(sorted(missing_keys))}")
        if extra_keys:
            details.append(f"unexpected keys: {', '.join(sorted(extra_keys))}")
        raise ValueError(f"Invalid search params; {'; '.join(details)}")

    return TrialHyperparameters(
        learning_rate=float(search_params["lr"]),
        optimizer_name=str(search_params["optimizer"]),
        activation_name=str(search_params["activation"]),
        batch_size=int(search_params["batch_size"]),
    )


def trial_hyperparameters_to_search_params(
    trial_hyperparameters: TrialHyperparameters,
) -> dict[str, Any]:
    """Translate internal runtime hyperparameters back to notebook-style keys."""

    return {
        "lr": trial_hyperparameters.learning_rate,
        "optimizer": trial_hyperparameters.optimizer_name,
        "activation": trial_hyperparameters.activation_name,
        "batch_size": trial_hyperparameters.batch_size,
    }

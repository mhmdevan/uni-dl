"""Dataset loading and label encoding for Lab 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd
from sklearn.model_selection import train_test_split

from lab1_news_classification.config import (
    ENCODED_LABEL_COLUMN,
    LABEL_COLUMN,
    LABEL_TO_ID,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
    TEST_SIZE,
    TEXT_COLUMN,
    VALIDATION_SIZE,
)


class DatasetValidationError(ValueError):
    """Raised when the news dataset has an invalid structure or values."""


@dataclass(frozen=True)
class NewsDataSplit:
    """Container for train, validation, and test dataframes."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_news_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load and validate the semicolon-separated news dataset."""

    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    dataframe = pd.read_csv(path, sep=";", dtype=str)
    return validate_news_dataframe(dataframe)


def validate_news_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and return a cleaned dataframe copy."""

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        joined_columns = ", ".join(missing_columns)
        raise DatasetValidationError(f"Dataset is missing required columns: {joined_columns}")

    cleaned = dataframe.loc[:, REQUIRED_COLUMNS].copy()
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)

    for column in REQUIRED_COLUMNS:
        cleaned[column] = cleaned[column].astype(str).str.strip()

    cleaned = cleaned[(cleaned[LABEL_COLUMN] != "") & (cleaned[TEXT_COLUMN] != "")]
    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise DatasetValidationError("Dataset does not contain valid news rows")

    return cleaned


def encode_labels(
    dataframe: pd.DataFrame,
    label_to_id: Mapping[str, int] = LABEL_TO_ID,
    label_column: str = LABEL_COLUMN,
    output_column: str = ENCODED_LABEL_COLUMN,
) -> pd.DataFrame:
    """Add a stable numeric label column based on the configured label mapping."""

    if label_column not in dataframe.columns:
        raise DatasetValidationError(f"Dataset is missing label column: {label_column}")

    labels = dataframe[label_column].astype(str)
    unknown_labels = sorted(set(labels) - set(label_to_id))
    if unknown_labels:
        joined_labels = ", ".join(unknown_labels)
        raise DatasetValidationError(f"Dataset contains unknown labels: {joined_labels}")

    encoded = dataframe.copy()
    encoded[output_column] = labels.map(label_to_id).astype("int64")
    return encoded


def get_class_distribution(
    dataframe: pd.DataFrame,
    label_column: str = LABEL_COLUMN,
) -> dict[str, int]:
    """Return class counts as a regular dictionary for logs and reports."""

    if label_column not in dataframe.columns:
        raise DatasetValidationError(f"Dataset is missing label column: {label_column}")

    return dataframe[label_column].value_counts().sort_index().to_dict()


def split_news_dataframe(
    dataframe: pd.DataFrame,
    label_column: str = ENCODED_LABEL_COLUMN,
    test_size: float = TEST_SIZE,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_SEED,
) -> NewsDataSplit:
    """Split encoded data into stratified train, validation, and test sets."""

    if label_column not in dataframe.columns:
        raise DatasetValidationError(f"Dataset is missing encoded label column: {label_column}")

    _validate_split_sizes(test_size=test_size, validation_size=validation_size)

    try:
        train_validation_df, test_df = train_test_split(
            dataframe,
            test_size=test_size,
            random_state=random_state,
            stratify=dataframe[label_column],
        )

        relative_validation_size = validation_size / (1.0 - test_size)
        train_df, validation_df = train_test_split(
            train_validation_df,
            test_size=relative_validation_size,
            random_state=random_state,
            stratify=train_validation_df[label_column],
        )
    except ValueError as exc:
        raise DatasetValidationError(f"Could not create stratified data split: {exc}") from exc

    return NewsDataSplit(
        train=train_df.reset_index(drop=True),
        validation=validation_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def _validate_split_sizes(test_size: float, validation_size: float) -> None:
    if not 0 < test_size < 1:
        raise DatasetValidationError("test_size must be between 0 and 1")

    if not 0 < validation_size < 1:
        raise DatasetValidationError("validation_size must be between 0 and 1")

    if test_size + validation_size >= 1:
        raise DatasetValidationError("test_size + validation_size must be less than 1")

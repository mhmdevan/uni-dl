from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lab1_news_classification.config import ENCODED_LABEL_COLUMN, LABEL_TO_ID
from lab1_news_classification.data import (
    DatasetValidationError,
    encode_labels,
    get_class_distribution,
    load_news_dataset,
    split_news_dataframe,
    validate_news_dataframe,
)


def write_dataset(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_news_dataset_reads_semicolon_csv_and_removes_invalid_rows(tmp_path: Path) -> None:
    dataset_path = write_dataset(
        tmp_path / "news.csv",
        "\n".join(
            [
                "category;content",
                "IT;New software update shipped",
                "business;   Market closes higher   ",
                "sport;",
                ";Missing category",
            ]
        ),
    )

    dataframe = load_news_dataset(dataset_path)

    assert list(dataframe.columns) == ["category", "content"]
    assert len(dataframe) == 2
    assert dataframe.loc[1, "content"] == "Market closes higher"


def test_validate_news_dataframe_rejects_missing_required_columns() -> None:
    dataframe = pd.DataFrame({"category": ["IT"], "title": ["Wrong column"]})

    with pytest.raises(DatasetValidationError, match="content"):
        validate_news_dataframe(dataframe)


def test_encode_labels_uses_stable_label_mapping() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["IT", "business", "crime", "sport"],
            "content": ["a", "b", "c", "d"],
        }
    )

    encoded = encode_labels(dataframe)

    assert encoded[ENCODED_LABEL_COLUMN].tolist() == [
        LABEL_TO_ID["IT"],
        LABEL_TO_ID["business"],
        LABEL_TO_ID["crime"],
        LABEL_TO_ID["sport"],
    ]
    assert str(encoded[ENCODED_LABEL_COLUMN].dtype) == "int64"


def test_encode_labels_rejects_unknown_labels() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["politics"],
            "content": ["Election news"],
        }
    )

    with pytest.raises(DatasetValidationError, match="politics"):
        encode_labels(dataframe)


def test_get_class_distribution_returns_sorted_counts() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport", "IT", "sport", "business"],
            "content": ["a", "b", "c", "d"],
        }
    )

    assert get_class_distribution(dataframe) == {
        "IT": 1,
        "business": 1,
        "sport": 2,
    }


def test_split_news_dataframe_creates_stratified_train_validation_test_sets() -> None:
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT", "business", "crime", "sport"] * 4,
                "content": [f"news {idx}" for idx in range(16)],
            }
        )
    )

    split = split_news_dataframe(
        dataframe,
        test_size=0.25,
        validation_size=0.25,
        random_state=7,
    )

    assert len(split.train) == 8
    assert len(split.validation) == 4
    assert len(split.test) == 4
    assert set(split.train["category"]) == {"IT", "business", "crime", "sport"}
    assert set(split.validation["category"]) == {"IT", "business", "crime", "sport"}
    assert set(split.test["category"]) == {"IT", "business", "crime", "sport"}


def test_split_news_dataframe_rejects_invalid_split_sizes() -> None:
    dataframe = encode_labels(
        pd.DataFrame(
            {
                "category": ["IT", "business", "crime", "sport"] * 2,
                "content": [f"news {idx}" for idx in range(8)],
            }
        )
    )

    with pytest.raises(DatasetValidationError, match="less than 1"):
        split_news_dataframe(dataframe, test_size=0.6, validation_size=0.4)

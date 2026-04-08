from __future__ import annotations

from pathlib import Path

from lab3_hyperparameter_optimization.data import (
    build_news_hpo_dataloaders,
    prepare_news_hpo_data,
)


class FakeVocab:
    def __call__(self, tokens: list[str]) -> list[int]:
        return [len(token) for token in tokens]

    def __len__(self) -> int:
        return 32


def write_news_dataset(path: Path) -> None:
    rows = ["category;content"]
    for label in ("IT", "business", "crime", "sport"):
        for index in range(5):
            rows.append(f"{label};{label} sample news {index}")
    path.write_text("\n".join(rows), encoding="utf-8")


def test_prepare_news_hpo_data_creates_fixed_train_validation_test_sets(tmp_path: Path) -> None:
    dataset_path = tmp_path / "ag_news.csv"
    write_news_dataset(dataset_path)

    def fake_vocab_builder(texts, *, tokenizer, min_freq):
        assert min_freq == 1
        assert callable(tokenizer)
        assert len(list(texts)) == 12
        return FakeVocab()

    prepared = prepare_news_hpo_data(
        dataset_path,
        test_size=0.2,
        validation_size=0.2,
        random_seed=42,
        tokenizer=lambda text: text.lower().split(),
        vocab_builder=fake_vocab_builder,
    )

    assert len(prepared.data_split.train) == 12
    assert len(prepared.data_split.validation) == 4
    assert len(prepared.data_split.test) == 4
    assert len(prepared.train_dataset) == 12
    assert len(prepared.validation_dataset) == 4
    assert len(prepared.test_dataset) == 4


def test_build_news_hpo_dataloaders_uses_trial_batch_size(tmp_path: Path) -> None:
    dataset_path = tmp_path / "ag_news.csv"
    write_news_dataset(dataset_path)

    prepared = prepare_news_hpo_data(
        dataset_path,
        test_size=0.2,
        validation_size=0.2,
        random_seed=42,
        tokenizer=lambda text: text.lower().split(),
        vocab_builder=lambda texts, *, tokenizer, min_freq: FakeVocab(),
    )

    dataloaders = build_news_hpo_dataloaders(prepared, batch_size=2, shuffle_train=False)
    first_batch = next(iter(dataloaders.train))

    assert first_batch.labels.shape[0] == 2
    assert dataloaders.validation.batch_size == 2
    assert dataloaders.test.batch_size == 2

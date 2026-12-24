from pathlib import Path

import pandas as pd
import pytest
import torch

from idpa.experiments.shared.dataset import loaders
from idpa.experiments.shared.dataset.fashion_mnist import FashionMnistDataset
from idpa.experiments.shared.dataset.loaders import (
    create_test_loader,
    create_training_loaders,
)
from idpa.experiments.shared.dataset.split import (
    TEST_CSV,
    TRAIN_CSV,
    VALIDATION_CSV,
    VALIDATION_PER_CLASS,
    split_train_validation,
)

NUM_CLASSES = 10
FAKE_ROWS_PER_CLASS = 1_200


def _fake_raw_train() -> pd.DataFrame:
    """Small stand-in for the raw training CSV; `pixel1` is a unique row id."""
    rows = NUM_CLASSES * FAKE_ROWS_PER_CLASS
    return pd.DataFrame(
        {
            "label": [i % NUM_CLASSES for i in range(rows)],
            "pixel1": range(rows),
        }
    )


def test_split_function_is_stratified_disjoint_and_complete() -> None:
    """Each class gives VALIDATION_PER_CLASS rows to validation; no row is lost."""
    raw = _fake_raw_train()
    train, validation = split_train_validation(raw, seed=1)

    assert (validation["label"].value_counts() == VALIDATION_PER_CLASS).all()
    assert len(validation["label"].value_counts()) == NUM_CLASSES
    assert (
        train["label"].value_counts() == FAKE_ROWS_PER_CLASS - VALIDATION_PER_CLASS
    ).all()

    train_ids = set(train["pixel1"])
    validation_ids = set(validation["pixel1"])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == set(raw["pixel1"])


def test_split_function_is_reproducible() -> None:
    """The same seed gives the same split, a different seed a different one."""
    raw = _fake_raw_train()
    train_a, validation_a = split_train_validation(raw, seed=1)
    train_b, validation_b = split_train_validation(raw, seed=1)
    _, validation_c = split_train_validation(raw, seed=2)

    assert train_a.equals(train_b)
    assert validation_a.equals(validation_b)
    assert set(validation_a["pixel1"]) != set(validation_c["pixel1"])


@pytest.fixture(scope="module")
def datasets() -> dict[str, FashionMnistDataset]:
    """Load each split once for all tests in this file."""
    return {
        "train": FashionMnistDataset(TRAIN_CSV),
        "validation": FashionMnistDataset(VALIDATION_CSV),
        "test": FashionMnistDataset(TEST_CSV),
    }


@pytest.mark.parametrize(
    ("split", "size", "per_class"),
    [
        ("train", 50_000, 5_000),
        ("validation", 10_000, 1_000),
        ("test", 10_000, 1_000),
    ],
)
def test_split_sizes_and_class_counts(
    datasets: dict[str, FashionMnistDataset],
    split: str,
    size: int,
    per_class: int,
) -> None:
    """The committed split files have the expected sizes and are stratified."""
    ds = datasets[split]
    counts = torch.bincount(ds.labels, minlength=NUM_CLASSES)

    assert len(ds) == size
    assert len(counts) == NUM_CLASSES
    assert (counts == per_class).all()


@pytest.mark.parametrize("path", [TRAIN_CSV, VALIDATION_CSV, TEST_CSV])
def test_split_files_are_real_csvs_not_lfs_pointers(path: Path) -> None:
    """The committed split files are real CSVs, not Git LFS pointer files."""
    with path.open("r", encoding="utf-8") as file:
        first_line = file.readline()

    assert first_line.startswith("label,pixel1,"), (
        f"{path} is not the real CSV. Install Git LFS and run `git lfs pull`."
    )


def test_item_format(datasets: dict[str, FashionMnistDataset]) -> None:
    """An item is a scaled, flattened float32 image and a long class index."""
    image, label = datasets["train"][0]

    assert image.shape == (784,)
    assert image.dtype == torch.float32
    assert image.min() >= 0.0
    assert image.max() <= 1.0
    assert label.dtype == torch.long
    assert 0 <= label.item() < NUM_CLASSES


def test_train_shuffle_is_reproducible() -> None:
    """The train order depends only on the run seed."""
    _, labels_a = next(iter(create_training_loaders(seed=1).train))
    _, labels_b = next(iter(create_training_loaders(seed=1).train))
    _, labels_c = next(iter(create_training_loaders(seed=2).train))

    assert torch.equal(labels_a, labels_b)
    assert not torch.equal(labels_a, labels_c)


def test_validation_order_is_fixed() -> None:
    """Validation is not shuffled, whatever the seed."""
    _, labels_a = next(iter(create_training_loaders(seed=1).validation))
    _, labels_b = next(iter(create_training_loaders(seed=2).validation))

    assert torch.equal(labels_a, labels_b)


def test_test_loader_keeps_file_order(
    datasets: dict[str, FashionMnistDataset],
) -> None:
    """The test loader is not shuffled: batches follow the order of test.csv."""
    _, labels = next(iter(create_test_loader()))

    assert torch.equal(labels, datasets["test"].labels[: len(labels)])


def test_training_loaders_do_not_need_the_test_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Training setup works without test.csv, so it can't read the test set."""
    monkeypatch.setattr(loaders, "TEST_CSV", tmp_path / "missing.csv")

    training_loaders = create_training_loaders(seed=1)

    assert not hasattr(training_loaders, "test")

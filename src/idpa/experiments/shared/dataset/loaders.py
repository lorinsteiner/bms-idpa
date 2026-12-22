from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from idpa.experiments.shared.dataset.fashion_mnist import FashionMnistDataset
from idpa.experiments.shared.dataset.split import TRAIN_CSV, VALIDATION_CSV, TEST_CSV

BATCH_SIZE = 32


@dataclass(frozen=True)
class FashionMnistLoaders:
    """The data loaders for one run, named so train, validation and test can't be
    mixed up."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader


def create_data_loaders(seed: int) -> FashionMnistLoaders:
    """Create the train, validation and test loaders for one run.

    Only the train loader is shuffled. It uses its own generator seeded with `seed`,
    so the order of every epoch depends only on the run seed. Validation and test
    keep a fixed order.
    """
    train = FashionMnistDataset(TRAIN_CSV)
    validation = FashionMnistDataset(VALIDATION_CSV)
    test = FashionMnistDataset(TEST_CSV)

    generator = torch.Generator().manual_seed(seed)

    train_data_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    validation_data_loader = DataLoader(validation, batch_size=BATCH_SIZE)
    test_data_loader = DataLoader(test, batch_size=BATCH_SIZE)

    return FashionMnistLoaders(
        train=train_data_loader,
        validation=validation_data_loader,
        test=test_data_loader,
    )

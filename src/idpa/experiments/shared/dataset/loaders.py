from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from idpa.experiments.shared.dataset.fashion_mnist import FashionMnistDataset
from idpa.experiments.shared.dataset.split import TEST_CSV, TRAIN_CSV, VALIDATION_CSV

BATCH_SIZE = 32


@dataclass(frozen=True)
class TrainingLoaders:
    """The data loaders used while training one run, named so train and validation
    can't be mixed up. The test set is deliberately not part of it."""

    train: DataLoader
    validation: DataLoader


def create_training_loaders(seed: int) -> TrainingLoaders:
    """Create the train and validation loaders for one run.

    Only the train loader is shuffled. It uses its own generator seeded with `seed`,
    so the order of every epoch depends only on the run seed. Validation keeps a
    fixed order.
    """
    train = FashionMnistDataset(TRAIN_CSV)
    validation = FashionMnistDataset(VALIDATION_CSV)

    generator = torch.Generator().manual_seed(seed)

    train_data_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    validation_data_loader = DataLoader(validation, batch_size=BATCH_SIZE)

    return TrainingLoaders(
        train=train_data_loader,
        validation=validation_data_loader,
    )


def create_test_loader() -> DataLoader:
    """Create the test loader for the final evaluation, in a fixed order.

    Kept separate from `create_training_loaders`, so training code can't reach the
    test set.
    """
    test = FashionMnistDataset(TEST_CSV)

    return DataLoader(test, batch_size=BATCH_SIZE)

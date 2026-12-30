from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import torch

from idpa.lib.ai.neuralnetwork.variant import Variant


class ExperimentType(StrEnum):
    PILOT = "pilot"
    MAIN = "main"
    SMOKE_TEST = "smoke-test"


@dataclass(frozen=True)
class EpochResult:
    variant: str  # variant id
    seed: int
    epoch_index: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float
    time_s: float


@dataclass(frozen=True)
class BatchResult:
    """Training values of one batch, measured before its weight update."""

    variant: str  # variant id
    seed: int
    epoch_index: int
    batch_index: int  # starts at 1 in every epoch
    train_loss: float
    train_accuracy: float


@dataclass(frozen=True)
class RunSummary:
    """Summary of a single run of an experiment, will be saved as CSV."""

    variant: str  # variant id
    seed: int
    best_validation_epoch: int
    best_validation_accuracy: float
    epochs_to_target_validation: int | None
    test_loss: float
    test_accuracy: float

    @classmethod
    def from_epochs(
        cls,
        variant: str,
        seed: int,
        epochs: Sequence[EpochResult],
        *,
        test_loss: float,
        test_accuracy: float,
        target_validation_accuracy: float | None = None,
    ) -> RunSummary:
        if not epochs:
            raise ValueError("Cannot compute RunSummary from an empty epochs sequence.")

        best_epoch = max(epochs, key=lambda epoch: epoch.validation_accuracy)
        epochs_to_target_validation: int | None = None

        if target_validation_accuracy is not None:
            for epoch in epochs:
                if epoch.validation_accuracy >= target_validation_accuracy:
                    epochs_to_target_validation = epoch.epoch_index
                    break

        return cls(
            variant=variant,
            seed=seed,
            best_validation_epoch=best_epoch.epoch_index,
            best_validation_accuracy=best_epoch.validation_accuracy,
            epochs_to_target_validation=epochs_to_target_validation,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
        )


@dataclass(frozen=True)
class RunResult:
    config: str
    seed: int
    epochs: Sequence[EpochResult]
    summary: RunSummary
    variant: Variant | None = None


@dataclass(frozen=True)
class SavedRunPaths:
    run_csv: Path
    summary_csv: Path


@dataclass(frozen=True)
class RunMetadata:
    """Configuration, Git revision and UTC start time of one training run."""

    experiment: ExperimentType
    variant_id: str
    variant: Variant
    seed: int
    epochs: int
    batch_size: int
    device: torch.device
    git_commit_hash: str
    timestamp: datetime

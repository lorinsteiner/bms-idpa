from pathlib import Path

import pytest
import torch
from torch import nn

from idpa.experiments.shared import settings
from idpa.experiments.shared.dataset.loaders import create_training_loaders
from idpa.experiments.shared.output import ExperimentType, experiment_output_dir
from idpa.experiments.shared.settings import DeviceType, init_settings
from idpa.experiments.shared.training import (
    MetricsTracker,
    TrainedRun,
    evaluate,
    train_and_save,
    train_run,
)
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.files import read_csv

if not hasattr(settings, "DEVICE"):
    init_settings(DeviceType.CPU)

from idpa.experiments.shared.variants import variants

EPOCHS = 2
CPU = torch.device("cpu")
CSV_COLUMNS = [
    "variant",
    "seed",
    "epoch_index",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "time_s",
]


@pytest.fixture(scope="module")
def output_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temporary output folder, so tests never write into the real `output/`."""
    return tmp_path_factory.mktemp("output")


@pytest.fixture(scope="module")
def k0_runs(output_dir: Path) -> tuple[TrainedRun, TrainedRun]:
    """Train K0 with seed 1 twice: once saved, once only trained."""
    first = train_and_save(
        variants[0], "K0", 1, EPOCHS, ExperimentType.PILOT, output_dir
    )
    second = train_run(variants[0], "K0", 1, EPOCHS)
    return first, second


def test_metrics_tracker_weights_loss_by_batch_size() -> None:
    """A smaller last batch counts per image, not as much as a full batch."""
    tracker = MetricsTracker()
    # Batch 1: 3 images, all predicted as class 0, labels 0, 0, 1 → 2 correct.
    tracker.update(
        torch.tensor(1.0),
        torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([0, 0, 1]),
    )
    # Batch 2: 1 image, predicted class 1, label 1 → 1 correct.
    tracker.update(
        torch.tensor(5.0),
        torch.tensor([[0.0, 1.0]]),
        torch.tensor([1]),
    )

    result = tracker.result()

    assert result.loss == pytest.approx((1.0 * 3 + 5.0 * 1) / 4)
    assert result.accuracy == pytest.approx(3 / 4)


def test_evaluate_untrained_model_is_near_chance() -> None:
    """An untrained model guesses: about 10 % accuracy with 10 classes."""
    model = NeuralNetwork(variants[0], "K0", 1)
    result = evaluate(
        model, create_training_loaders(1).validation, nn.CrossEntropyLoss(), CPU
    )

    assert 0.05 < result.accuracy < 0.15


def test_train_run_learns(k0_runs: tuple[TrainedRun, TrainedRun]) -> None:
    """K0 clearly beats chance after training and records every epoch in order."""
    epochs = k0_runs[0].epochs

    assert [r.epoch_index for r in epochs] == list(range(1, EPOCHS + 1))
    assert epochs[-1].validation_accuracy > 0.8
    assert all(0.0 <= r.train_accuracy <= 1.0 for r in epochs)
    assert all(r.time_s > 0 for r in epochs)


def test_train_run_is_reproducible(k0_runs: tuple[TrainedRun, TrainedRun]) -> None:
    """Same variant and seed give identical numbers, except the measured time."""
    first, second = k0_runs

    for a, b in zip(first.epochs, second.epochs, strict=True):
        assert a.train_loss == b.train_loss
        assert a.train_accuracy == b.train_accuracy
        assert a.validation_loss == b.validation_loss
        assert a.validation_accuracy == b.validation_accuracy


def test_train_run_returns_final_model(
    k0_runs: tuple[TrainedRun, TrainedRun],
) -> None:
    """The returned model is the one after the last epoch, ready for the test set."""
    run = k0_runs[0]
    validation = evaluate(
        run.model, create_training_loaders(1).validation, nn.CrossEntropyLoss(), CPU
    )

    assert validation.loss == pytest.approx(run.epochs[-1].validation_loss)
    assert validation.accuracy == run.epochs[-1].validation_accuracy


def test_train_and_save_writes_epoch_csv(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """A saved run writes one CSV with one row per epoch into `output_dir`."""
    run_dir = experiment_output_dir(ExperimentType.PILOT, output_dir=output_dir)
    csv_files = list(run_dir.glob("K0_seed-1_*.csv"))

    assert len(csv_files) == 1
    rows = read_csv(csv_files[0])
    assert len(rows) == EPOCHS
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert float(rows[-1]["validation_accuracy"]) == pytest.approx(
        k0_runs[0].epochs[-1].validation_accuracy
    )

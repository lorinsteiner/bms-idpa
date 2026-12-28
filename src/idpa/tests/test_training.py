from pathlib import Path

import pytest
import torch
from torch import nn

from idpa.experiments.shared import training
from idpa.experiments.shared.dataset.loaders import create_training_loaders
from idpa.experiments.shared.metrics import Metrics, MetricsTracker, evaluate
from idpa.experiments.shared.output import (
    BatchResult,
    EpochResult,
    ExperimentType,
    RunSummary,
    batches_csv_path,
    replace_run_summary,
    run_csv_path,
    summary_csv_path,
)
from idpa.experiments.shared.output.results import model_path
from idpa.experiments.shared.training import TrainedRun, train_and_save
from idpa.experiments.shared.variants import variants
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.files import read_csv
from idpa.tests.conftest import EPOCHS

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

    result, _ = tracker.result()

    assert result.loss == pytest.approx((1.0 * 3 + 5.0 * 1) / 4)
    assert result.accuracy == pytest.approx(3 / 4)


def test_metrics_tracker_returns_metrics_of_each_batch() -> None:
    """`result` also returns the values of each batch alone, in order."""
    tracker = MetricsTracker()
    tracker.update(torch.tensor(1.0), torch.tensor([[1.0, 0.0]]), torch.tensor([0]))

    tracker.update(
        torch.tensor(5.0),
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([0, 1]),
    )

    _, batches = tracker.result()

    assert batches == [Metrics(loss=1.0, accuracy=1.0), Metrics(loss=5.0, accuracy=0.5)]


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


def test_train_run_records_every_batch_in_order(
    k0_runs: tuple[TrainedRun, TrainedRun],
) -> None:
    """50,000 images in batches of 32 give 1,563 batches per epoch."""
    batches = k0_runs[0].batches

    assert [(b.epoch_index, b.batch_index) for b in batches] == [
        (epoch, batch) for epoch in range(1, EPOCHS + 1) for batch in range(1, 1564)
    ]


def test_batches_average_to_epoch_values(
    k0_runs: tuple[TrainedRun, TrainedRun],
) -> None:
    """Weighted by batch size, the batch values give the values of their epoch."""
    run = k0_runs[0]
    # 50,000 = 1,562 full batches of 32 and one last batch of 16.
    sizes = [32] * 1562 + [16]

    for epoch in run.epochs:
        batches = [b for b in run.batches if b.epoch_index == epoch.epoch_index]
        pairs = list(zip(batches, sizes, strict=True))

        loss = sum(b.train_loss * size for b, size in pairs) / 50_000
        accuracy = sum(b.train_accuracy * size for b, size in pairs) / 50_000

        assert loss == pytest.approx(epoch.train_loss)
        assert accuracy == pytest.approx(epoch.train_accuracy)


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
    path = run_csv_path(ExperimentType.PILOT, "K0", 1, output_dir=output_dir)

    assert path.exists()
    rows = read_csv(path)
    assert len(rows) == EPOCHS
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert float(rows[-1]["validation_accuracy"]) == pytest.approx(
        k0_runs[0].epochs[-1].validation_accuracy
    )


def test_train_and_save_writes_batch_csv(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """A saved run writes one CSV with one row per batch next to its epoch CSV."""
    path = batches_csv_path(ExperimentType.PILOT, "K0", 1, output_dir=output_dir)

    rows = read_csv(path)
    batches = k0_runs[0].batches
    assert len(rows) == len(batches)
    assert list(rows[0].keys()) == [
        "variant",
        "seed",
        "epoch_index",
        "batch_index",
        "train_loss",
        "train_accuracy",
    ]
    assert float(rows[-1]["train_loss"]) == batches[-1].train_loss
    assert float(rows[-1]["train_accuracy"]) == batches[-1].train_accuracy


def test_train_and_save_writes_model_weights(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """The saved weights are those of the model after the last epoch."""
    path = model_path(ExperimentType.PILOT, "K0", 1, output_dir=output_dir)
    saved = torch.load(path)
    trained = k0_runs[0].model.state_dict()

    assert saved.keys() == trained.keys()
    for name, tensor in saved.items():
        assert torch.equal(tensor, trained[name])


def test_train_and_save_removes_old_summary_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retraining a run removes its summary row, which describes the old model."""
    epochs = [EpochResult("K0", 1, 1, 0.5, 0.8, 0.5, 0.8, 1.0)]
    batches = [BatchResult("K0", 1, 1, 1, 0.5, 0.8)]
    # Replace the real training with a fast stub: this test is about the files.
    monkeypatch.setattr(
        training,
        "train_run",
        lambda *args: TrainedRun(NeuralNetwork(variants[0], "K0", 1), epochs, batches),
    )
    path = summary_csv_path(ExperimentType.PILOT, output_dir=tmp_path)
    for variant_id in ("K0", "K1"):
        replace_run_summary(
            RunSummary.from_epochs(
                variant_id, 1, epochs, test_loss=0.5, test_accuracy=0.8
            ),
            path,
        )

    train_and_save(variants[0], "K0", 1, 1, ExperimentType.PILOT, CPU, tmp_path)

    assert [row["variant"] for row in read_csv(path)] == ["K1"]

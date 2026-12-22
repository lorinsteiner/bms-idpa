from pathlib import Path

import pytest
import torch
from torch import nn

from idpa.experiments.shared import settings
from idpa.experiments.shared.dataset.loaders import create_data_loaders
from idpa.experiments.shared.output import ExperimentType, experiment_output_dir
from idpa.experiments.shared.settings import DeviceType, init_settings
from idpa.experiments.shared.training import evaluate, train_run
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.files import read_csv

if not hasattr(settings, "DEVICE"):
    init_settings(DeviceType.CPU)

from idpa.experiments.shared.variants import variants

EPOCHS = 2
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
def k0_runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[list, list, Path]:
    """Train K0 with seed 1 twice into a temporary output folder."""
    output_dir = tmp_path_factory.mktemp("output")
    first = train_run(variants[0], "K0", 1, EPOCHS, ExperimentType.PILOT, output_dir)
    second = train_run(variants[0], "K0", 1, EPOCHS, ExperimentType.PILOT, output_dir)
    return first, second, output_dir


def test_evaluate_untrained_model_is_near_chance() -> None:
    """An untrained model guesses: about 10 % accuracy with 10 classes."""
    model = NeuralNetwork(variants[0], "K0", 1)
    result = evaluate(
        model,
        create_data_loaders(1).validation,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert 0.05 < result.accuracy < 0.15


def test_train_run_learns(k0_runs: tuple[list, list, Path]) -> None:
    """K0 clearly beats chance after training and records every epoch in order."""
    results, _, _ = k0_runs

    assert [r.epoch_index for r in results] == list(range(1, EPOCHS + 1))
    assert results[-1].validation_accuracy > 0.8
    assert all(0.0 <= r.train_accuracy <= 1.0 for r in results)
    assert all(r.time_s > 0 for r in results)


def test_train_run_is_reproducible(k0_runs: tuple[list, list, Path]) -> None:
    """Same variant and seed give identical numbers, except the measured time."""
    first, second, _ = k0_runs

    for a, b in zip(first, second, strict=True):
        assert a.train_loss == b.train_loss
        assert a.train_accuracy == b.train_accuracy
        assert a.validation_loss == b.validation_loss
        assert a.validation_accuracy == b.validation_accuracy


def test_train_run_writes_csv_to_output_dir(k0_runs: tuple[list, list, Path]) -> None:
    """Each run writes one CSV with one row per epoch into `output_dir`."""
    _, _, output_dir = k0_runs
    run_dir = experiment_output_dir(ExperimentType.PILOT, output_dir=output_dir)
    csv_files = sorted(run_dir.glob("K0_seed-1_*.csv"))

    assert len(csv_files) == 2
    rows = read_csv(csv_files[0])
    assert len(rows) == EPOCHS
    assert list(rows[0].keys()) == CSV_COLUMNS

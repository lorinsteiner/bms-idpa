from pathlib import Path

import pytest
import torch
from torch import nn

from idpa.experiments.shared.dataset.loaders import create_test_loader
from idpa.experiments.shared.evaluation import evaluate_run, load_model
from idpa.experiments.shared.metrics import evaluate
from idpa.experiments.shared.output import ExperimentType, summary_csv_path
from idpa.experiments.shared.output.results import model_path
from idpa.experiments.shared.training import TrainedRun
from idpa.experiments.shared.variants import variants
from idpa.lib.files import read_csv

CPU = torch.device("cpu")


def test_load_model_restores_trained_weights(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """A loaded model has the saved weights, not new random initial weights."""
    path = model_path(ExperimentType.PILOT, "K0", 1, output_dir=output_dir)
    loaded = load_model(variants[0], "K0", 1, path, CPU)
    trained = k0_runs[0].model.state_dict()

    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, trained[name])


def test_evaluate_run_tests_final_model_and_writes_summary(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """The summary holds the test metrics of the final model and the epoch values."""
    run = k0_runs[0]
    expected = evaluate(run.model, create_test_loader(), nn.CrossEntropyLoss(), CPU)
    best = max(run.epochs, key=lambda epoch: epoch.validation_accuracy)

    summary = evaluate_run(
        variants[0], "K0", 1, ExperimentType.PILOT, 0.5, CPU, output_dir=output_dir
    )

    assert summary.test_loss == pytest.approx(expected.loss)
    assert summary.test_accuracy == expected.accuracy
    assert summary.best_validation_epoch == best.epoch_index
    assert summary.best_validation_accuracy == pytest.approx(best.validation_accuracy)
    # K0 passes 50 % validation accuracy in the first epoch.
    assert summary.epochs_to_target_validation == 1

    rows = read_csv(summary_csv_path(ExperimentType.PILOT, output_dir=output_dir))
    assert len(rows) == 1
    assert rows[0]["variant"] == "K0"
    assert rows[0]["seed"] == "1"
    assert float(rows[0]["test_accuracy"]) == pytest.approx(summary.test_accuracy)


def test_evaluate_run_twice_keeps_one_row(
    k0_runs: tuple[TrainedRun, TrainedRun], output_dir: Path
) -> None:
    """A second evaluation replaces the row of the run instead of adding one."""
    evaluate_run(
        variants[0], "K0", 1, ExperimentType.PILOT, 0.5, CPU, output_dir=output_dir
    )
    evaluate_run(
        variants[0], "K0", 1, ExperimentType.PILOT, None, CPU, output_dir=output_dir
    )

    rows = read_csv(summary_csv_path(ExperimentType.PILOT, output_dir=output_dir))
    assert len(rows) == 1
    # The row is the one from the last call, without a target.
    assert rows[0]["epochs_to_target_validation"] == ""

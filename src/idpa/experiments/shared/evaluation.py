"""Final evaluation of a finished run on the test set.

This step runs after training and reads the files that `train_and_save` wrote.
It is the only place that loads the test set.
"""

from pathlib import Path

import torch

from idpa.experiments.shared.dataset.loaders import create_test_loader
from idpa.experiments.shared.metrics import evaluate
from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    ExperimentType,
    RunSummary,
    replace_run_summary,
    run_csv_path,
    summary_csv_path,
)
from idpa.experiments.shared.output.results import load_run_epochs, model_path
from idpa.lib.ai.neuralnetwork.loss import loss_module
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.ai.neuralnetwork.variant import Variant


def load_model(
    variant: Variant, variant_id: str, seed: int, path: Path, device: torch.device
) -> NeuralNetwork:
    """Rebuild the network of `variant` and load the saved weights from `path`.

    The saved file holds only the weights, so the network is built first with the
    same layers. Loading then replaces its random initial weights.
    """
    model = NeuralNetwork(variant, variant_id, seed)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    return model


def evaluate_run(
    variant: Variant,
    variant_id: str,
    seed: int,
    experiment: ExperimentType,
    target_validation_accuracy: float | None,
    device: torch.device,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> RunSummary:
    """Evaluate the final model of one run on the test set and save its summary.

    Reads the epoch CSV and the model weights that `train_and_save` wrote, then
    writes one `RunSummary` row to `summary.csv`. An older row of the same run is
    replaced, so evaluating a run twice still leaves one row.

    `target_validation_accuracy` is the target for the learning speed. With `None`,
    `epochs_to_target_validation` stays empty.
    """
    epochs = load_run_epochs(
        run_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    )
    model = load_model(
        variant,
        variant_id,
        seed,
        model_path(experiment, variant_id, seed, output_dir=output_dir),
        device,
    )

    loader = create_test_loader()
    loss_fn = loss_module(variant.lossFunction)

    test_metrics = evaluate(model, loader, loss_fn, device)

    summary = RunSummary.from_epochs(
        variant_id,
        seed,
        epochs,
        test_loss=test_metrics.loss,
        test_accuracy=test_metrics.accuracy,
        target_validation_accuracy=target_validation_accuracy,
    )
    replace_run_summary(summary, summary_csv_path(experiment, output_dir=output_dir))

    return summary

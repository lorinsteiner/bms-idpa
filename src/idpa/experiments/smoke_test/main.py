from pathlib import Path

import torch

from idpa.experiments.shared.aggregation import aggregate_results
from idpa.experiments.shared.evaluation import evaluate_run
from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    ExperimentType,
    RunSummary,
    learning_curves_path,
    most_changed_batches_path,
)
from idpa.experiments.shared.plotting import (
    save_learning_curves,
    save_most_changed_batches,
)
from idpa.experiments.shared.random import enable_determinism, seeds
from idpa.experiments.shared.training import train_and_save
from idpa.experiments.shared.variants import baseline

SMOKE_TEST_EPOCHS = 10


def run(
    device: torch.device,
    epochs: int = SMOKE_TEST_EPOCHS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> RunSummary:
    """Run K0 with one seed through training, evaluation, aggregation and plotting.

    The results go into their own folder.
    """
    enable_determinism()
    experiment = ExperimentType.SMOKE_TEST
    seed = seeds[0]

    trained = train_and_save(
        baseline, "K0", seed, epochs, experiment, device, output_dir
    )
    summary = evaluate_run(baseline, "K0", seed, experiment, None, device, output_dir)
    aggregate_results(experiment, output_dir)
    curves_paths = save_learning_curves(
        trained.epochs,
        trained.batches,
        learning_curves_path(experiment, "K0", seed, output_dir=output_dir),
    )

    batches_paths = save_most_changed_batches(
        trained.batches,
        most_changed_batches_path(experiment, "K0", seed, output_dir=output_dir),
    )

    print(f"Final validation accuracy: {trained.epochs[-1].validation_accuracy:.4f}")
    print(f"Test accuracy: {summary.test_accuracy:.4f}")
    print(f"Learning curves: {', '.join(map(str, curves_paths))}")
    print(f"Most changed batches: {', '.join(map(str, batches_paths))}")

    return summary

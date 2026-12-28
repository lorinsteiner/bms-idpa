from pathlib import Path

import torch

from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    BatchResult,
    EpochResult,
    ExperimentType,
    experiment_output_dir,
)
from idpa.experiments.shared.plotting import (
    save_seeds_learning_curves,
    save_seeds_most_changed_batches,
)
from idpa.experiments.shared.random import enable_determinism, seeds
from idpa.experiments.shared.training import train_and_save
from idpa.experiments.shared.variants import baseline

# Longer than the epoch count (20) we expect to choose, so the curves show what comes after.
PILOT_EPOCHS = 30


def run(
    device: torch.device,
    epochs: int = PILOT_EPOCHS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    """Train K0 with every seed and draw all seeds into shared diagrams.

    The epoch count and the target accuracy are chosen from these results, so the
    pilot uses only the validation set. It never evaluates on the test set and
    therefore writes no `summary.csv`.
    """
    print("PILOT")
    print(f"Starting on {device} with {epochs} epochs and {len(seeds)} seeds")

    enable_determinism()
    experiment = ExperimentType.PILOT
    all_epochs: list[EpochResult] = []
    all_batches: list[BatchResult] = []

    for seed in seeds:
        print(f"Seed {seed}")
        trained = train_and_save(
            baseline, "K0", seed, epochs, experiment, device, output_dir
        )
        all_epochs.extend(trained.epochs)
        all_batches.extend(trained.batches)

    folder = experiment_output_dir(experiment, output_dir=output_dir)
    curves_paths = save_seeds_learning_curves(
        all_epochs, all_batches, folder / "K0_learning_curves"
    )
    batches_paths = save_seeds_most_changed_batches(
        all_batches, folder / "K0_most_changed_batches"
    )

    print(f"Learning curves: {', '.join(map(str, curves_paths))}")
    print(f"Most changed batches: {', '.join(map(str, batches_paths))}")

from pathlib import Path

import torch

from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    BatchResult,
    EpochResult,
    ExperimentType,
    batches_csv_path,
    experiment_output_dir,
    run_csv_path,
)
from idpa.experiments.shared.output.results import load_run_batches, load_run_epochs
from idpa.experiments.shared.plotting import (
    save_seeds_learning_curves,
    save_seeds_most_changed_batches,
)
from idpa.experiments.shared.random import enable_determinism, seeds
from idpa.experiments.shared.training import is_run_finished, train_and_save
from idpa.experiments.shared.variants import variants

# Longer than the epoch count (20) we expect to choose, so the curves show what comes after.
MAIN_EPOCHS = 30


def run(
    device: torch.device,
    epochs: int = MAIN_EPOCHS,
    variant_ids: list[int] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> None:
    """Run selected variants across all seeds and plot the results per variant.

    Reuse completed runs unless `overwrite` is set. Include both loaded and
    newly trained runs in the plots.
    """
    print("MAIN")
    print(f"Starting on {device} with {epochs} epochs and {len(seeds)} seeds")

    enable_determinism()
    experiment = ExperimentType.MAIN
    folder = experiment_output_dir(experiment, output_dir=output_dir)

    if variant_ids is None:
        variant_ids = list(range(len(variants)))
        print(f"Training all variants: {variant_ids}")

    for i, variant in enumerate(variants):
        if i not in variant_ids:
            continue
        print(f"Variant K{i}")

        all_epochs: list[EpochResult] = []
        all_batches: list[BatchResult] = []

        for seed in seeds:
            print(f"Seed {seed}")

            if not overwrite and is_run_finished(
                experiment, f"K{i}", seed, epochs, output_dir
            ):
                print(f"Run K{i} seed {seed} already finished, skipping.")
                all_epochs.extend(
                    load_run_epochs(
                        run_csv_path(experiment, f"K{i}", seed, output_dir=output_dir)
                    )
                )
                all_batches.extend(
                    load_run_batches(
                        batches_csv_path(
                            experiment, f"K{i}", seed, output_dir=output_dir
                        )
                    )
                )
            else:
                print(f"Run K{i} seed {seed}, training now.")

                trained = train_and_save(
                    variant, f"K{i}", seed, epochs, experiment, device, output_dir
                )
                all_epochs.extend(trained.epochs)
                all_batches.extend(trained.batches)

        curves_paths = save_seeds_learning_curves(
            all_epochs, all_batches, folder / f"K{i}_learning_curves"
        )
        batches_paths = save_seeds_most_changed_batches(
            all_batches, folder / f"K{i}_most_changed_batches"
        )

        print(f"Learning curves: {', '.join(map(str, curves_paths))}")
        print(f"Most changed batches: {', '.join(map(str, batches_paths))}")

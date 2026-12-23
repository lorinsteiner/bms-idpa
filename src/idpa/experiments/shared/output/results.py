from collections.abc import Sequence
from pathlib import Path

from idpa.experiments.shared.output import (
    EpochResult,
    ExperimentType,
    RunResult,
    RunSummary,
    SavedRunPaths,
)
from idpa.experiments.shared.paths import PROJECT_ROOT
from idpa.lib.files import append_csv_row, read_csv, save_csv

# Absolute, so results land in the project root no matter where Python is started from
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "experiments"
DEFAULT_SUMMARY_FILENAME = "summary.csv"


def build_prefix(variant_id: str, seed: int) -> str:
    """File name of one run without its extension, for example `K0_seed-1`.

    The name has no timestamp, so a later step such as `evaluate_run` finds the
    files of a run again. Running the same run again overwrites its files.
    """
    return f"{variant_id}_seed-{seed}"


def experiment_output_dir(
    experiment: ExperimentType,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    return output_dir / experiment.value


def run_csv_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}.csv"
    )


def summary_csv_path(
    experiment: ExperimentType,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    filename: str = DEFAULT_SUMMARY_FILENAME,
) -> Path:
    return experiment_output_dir(experiment, output_dir=output_dir) / filename


def model_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Path of the saved model weights of one run, next to its epoch CSV."""
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}.pt"
    )


def save_run_epochs(epochs: Sequence[EpochResult], path: Path) -> Path:
    return save_csv(path, epochs)


def append_run_summary(summary: RunSummary, path: Path) -> Path:
    return append_csv_row(path, summary)


def save_run_summaries(summaries: Sequence[RunSummary], path: Path) -> Path:
    return save_csv(path, summaries)


def save_run_result(
    result: RunResult,
    experiment: ExperimentType,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    summary_filename: str = DEFAULT_SUMMARY_FILENAME,
) -> SavedRunPaths:
    run_path = run_csv_path(
        experiment,
        result.config,
        result.seed,
        output_dir=output_dir,
    )
    summary_path = summary_csv_path(
        experiment,
        output_dir=output_dir,
        filename=summary_filename,
    )

    save_run_epochs(result.epochs, run_path)
    append_run_summary(result.summary, summary_path)

    return SavedRunPaths(run_csv=run_path, summary_csv=summary_path)


def load_run_epochs(path: Path) -> list[EpochResult]:
    """Read an epoch CSV written by `save_run_epochs` back into `EpochResult` rows.

    The CSV holds every value as text, so each column is converted back to its type.
    """
    rows = read_csv(path)
    results: list[EpochResult] = []

    for row in rows:
        epoch_result = EpochResult(
            variant=row["variant"],
            seed=int(row["seed"]),
            epoch_index=int(row["epoch_index"]),
            train_loss=float(row["train_loss"]),
            train_accuracy=float(row["train_accuracy"]),
            validation_loss=float(row["validation_loss"]),
            validation_accuracy=float(row["validation_accuracy"]),
            time_s=float(row["time_s"]),
        )
        results.append(epoch_result)

    return results

from collections.abc import Sequence
from pathlib import Path

from idpa.experiments.shared.output import (
    BatchResult,
    EpochResult,
    ExperimentType,
    RunResult,
    RunSummary,
    SavedRunPaths,
)
from idpa.experiments.shared.output.data import RunMetadata
from idpa.experiments.shared.paths import PROJECT_ROOT
from idpa.lib.files import append_csv_row, read_csv, save_csv, save_json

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


def batches_csv_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Path of the batch values of one run, next to its epoch CSV."""
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}_batches.csv"
    )


def figure_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    name: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Path of a figure of one run.

    It has no file extension, and should not have one!
    """
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}_{name}"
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


def completion_marker_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Path of a marker file that indicates that one run has been completed.

    The file is empty, and its existence is used to check if the run has been
    completed. It is written after the model weights have been saved, so it is
    only present if the run has been fully trained and saved.
    """
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}.done"
    )


def metadata_path(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Path of the metadata JSON file of one run, next to its epoch CSV."""
    return (
        experiment_output_dir(experiment, output_dir=output_dir)
        / f"{build_prefix(variant_id, seed)}_metadata.json"
    )


def save_run_epochs(epochs: Sequence[EpochResult], path: Path) -> Path:
    return save_csv(path, epochs)


def save_run_batches(batches: Sequence[BatchResult], path: Path) -> Path:
    return save_csv(path, batches)


def append_run_summary(summary: RunSummary, path: Path) -> Path:
    return append_csv_row(path, summary)


def remove_run_summary(variant_id: str, seed: int, path: Path) -> None:
    """Remove the summary row of one run from the summary CSV at `path`.

    Training calls this before it saves a new model, so a row in the summary CSV
    always belongs to the model that is saved now. Without a matching row, the
    file stays unchanged. If no row is left, the file is deleted.
    """
    if not path.exists():
        return

    rows = read_csv(path)
    kept = [
        row for row in rows if (row["variant"], row["seed"]) != (variant_id, str(seed))
    ]

    if len(kept) == len(rows):
        return
    if kept:
        # The rows stay text, so values such as an empty learning speed are kept as is.
        save_csv(path, kept)
    else:
        path.unlink()


def replace_run_summary(summary: RunSummary, path: Path) -> Path:
    """Write the summary row of one run, replacing an older row of the same run.

    The summary CSV then has exactly one row per variant and seed, even if a run is
    evaluated more than once.
    """
    remove_run_summary(summary.variant, summary.seed, path)
    return append_run_summary(summary, path)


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
    replace_run_summary(result.summary, summary_path)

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


def load_run_batches(path: Path) -> list[BatchResult]:
    """Read a batch CSV written by `save_run_batches` back into `BatchResult` rows.

    The CSV holds every value as text, so each column is converted back to its type.
    """
    rows = read_csv(path)
    results: list[BatchResult] = []

    for row in rows:
        batch_result = BatchResult(
            variant=row["variant"],
            seed=int(row["seed"]),
            epoch_index=int(row["epoch_index"]),
            batch_index=int(row["batch_index"]),
            train_loss=float(row["train_loss"]),
            train_accuracy=float(row["train_accuracy"]),
        )
        results.append(batch_result)

    return results


def save_run_metadata(
    metadata: RunMetadata,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Write one run's metadata as JSON and return the saved path."""
    path = metadata_path(
        metadata.experiment, metadata.variant_id, metadata.seed, output_dir=output_dir
    )
    save_json(path, metadata)
    return path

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
from idpa.lib.files import append_csv_row, filename, save_csv

# Absolute, so results land in the project root no matter where Python is started from
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "experiments"
DEFAULT_SUMMARY_FILENAME = "summary.csv"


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
    prefix = f"{variant_id}_seed-{seed}"
    return experiment_output_dir(experiment, output_dir=output_dir) / filename(
        prefix, "csv"
    )


def summary_csv_path(
    experiment: ExperimentType,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    filename: str = DEFAULT_SUMMARY_FILENAME,
) -> Path:
    return experiment_output_dir(experiment, output_dir=output_dir) / filename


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

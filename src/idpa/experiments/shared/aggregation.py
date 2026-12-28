"""Aggregate the run summaries of an experiment across seeds."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    ExperimentType,
    experiment_output_dir,
    summary_csv_path,
)
from idpa.lib.files import read_csv_dataframe

# The He and the Xavier configuration of each activation function, as (He, Xavier).
# This is the 3 x 2 design of K0 to K5 in `variants.py`.
INITIALIZATION_PAIRS = {
    "ReLU": ("K0", "K1"),
    "Sigmoid": ("K2", "K3"),
    "Tanh": ("K4", "K5"),
}


INITIALIZATION_COLUMNS = [
    "activation",
    "he_variant",
    "xavier_variant",
    "he_test_accuracy_mean",
    "xavier_test_accuracy_mean",
    "he_runs_reaching_target",
    "xavier_runs_reaching_target",
    "he_epochs_to_target_mean",
    "xavier_epochs_to_target_mean",
    "test_accuracy_he_minus_xavier",
    "epochs_to_target_he_minus_xavier",
]


@dataclass(frozen=True)
class AggregatedResults:
    """Both aggregated tables of an experiment."""

    by_variant: pd.DataFrame
    initializations: pd.DataFrame


def aggregate_by_variant(summaries: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration, sorted K0 to K11.

    The standard deviation divides by n - 1. The learning speed counts only runs
    that reached the target, `runs_reaching_target` says how many. Needs K0.
    """
    result = summaries.groupby("variant").agg(
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_median=("test_accuracy", "median"),
        test_accuracy_std=("test_accuracy", "std"),
        test_accuracy_min=("test_accuracy", "min"),
        test_accuracy_max=("test_accuracy", "max"),
        epochs_to_target_mean=("epochs_to_target_validation", "mean"),
        runs_reaching_target=("epochs_to_target_validation", "count"),
        runs=("seed", "count"),
    )

    result["test_accuracy_range"] = (
        result["test_accuracy_max"] - result["test_accuracy_min"]
    )
    result["test_accuracy_diff_to_k0"] = (
        result["test_accuracy_mean"] - result["test_accuracy_mean"].loc["K0"]
    )

    result = result.sort_index(key=lambda x: x.str.removeprefix("K").astype(int))

    return result


def compare_initializations(by_variant: pd.DataFrame) -> pd.DataFrame:
    """He minus Xavier per activation function.

    Positive accuracy difference: He is better. Negative epochs difference: He
    learns faster. Incomplete pairs are left out.
    """
    accuracy = by_variant["test_accuracy_mean"]
    epochs_to_target = by_variant["epochs_to_target_mean"]

    rows = []
    for activation, (he_id, xavier_id) in INITIALIZATION_PAIRS.items():
        if he_id not in by_variant.index or xavier_id not in by_variant.index:
            continue

        he_test_accuracy_mean = accuracy.loc[he_id]
        xavier_test_accuracy_mean = accuracy.loc[xavier_id]
        he_epochs_to_target_mean = epochs_to_target.loc[he_id]
        xavier_epochs_to_target_mean = epochs_to_target.loc[xavier_id]

        rows.append(
            {
                "activation": activation,
                "he_variant": he_id,
                "xavier_variant": xavier_id,
                "he_test_accuracy_mean": he_test_accuracy_mean,
                "xavier_test_accuracy_mean": xavier_test_accuracy_mean,
                "he_runs_reaching_target": by_variant.loc[
                    he_id, "runs_reaching_target"
                ],
                "xavier_runs_reaching_target": by_variant.loc[
                    xavier_id, "runs_reaching_target"
                ],
                "he_epochs_to_target_mean": he_epochs_to_target_mean,
                "xavier_epochs_to_target_mean": xavier_epochs_to_target_mean,
                "test_accuracy_he_minus_xavier": he_test_accuracy_mean
                - xavier_test_accuracy_mean,
                "epochs_to_target_he_minus_xavier": he_epochs_to_target_mean
                - xavier_epochs_to_target_mean,
            }
        )

    return pd.DataFrame(rows, columns=INITIALIZATION_COLUMNS).set_index("activation")


def aggregate_results(
    experiment: ExperimentType, output_dir: Path = DEFAULT_OUTPUT_DIR
) -> AggregatedResults:
    """Aggregate `summary.csv` and save both tables next to it.

    Without a complete He and Xavier pair, `initializations` is empty and not saved.
    """
    summaries = read_csv_dataframe(summary_csv_path(experiment, output_dir=output_dir))

    by_variant = aggregate_by_variant(summaries)
    initializations = compare_initializations(by_variant)

    folder = experiment_output_dir(experiment, output_dir=output_dir)
    save_table(by_variant, folder / "by_variant")
    if not initializations.empty:
        save_table(initializations, folder / "initializations")

    return AggregatedResults(by_variant, initializations)


def save_table(table: pd.DataFrame, path: Path) -> None:
    """Save `table` as `<path>.csv` and `<path>.md`.

    `astype(object)` keeps counts as integers in the Markdown.
    """
    table.to_csv(path.with_suffix(".csv"))
    path.with_suffix(".md").write_text(table.astype(object).to_markdown(floatfmt=".4f"))

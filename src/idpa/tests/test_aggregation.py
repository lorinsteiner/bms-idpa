import math
from pathlib import Path

import pandas as pd
import pytest

from idpa.experiments.shared.aggregation import (
    INITIALIZATION_COLUMNS,
    aggregate_by_variant,
    aggregate_results,
    compare_initializations,
)
from idpa.experiments.shared.output import (
    ExperimentType,
    experiment_output_dir,
    summary_csv_path,
)
from idpa.lib.files import read_csv_dataframe

COLUMNS = [
    "variant",
    "seed",
    "best_validation_epoch",
    "best_validation_accuracy",
    "epochs_to_target_validation",
    "test_loss",
    "test_accuracy",
]
NAN = float("nan")

# Two configurations with three seeds each. The numbers are chosen so the
# expected results can be calculated by hand. K1 seed 2 never reaches the target.
ROWS = [
    ("K0", 1, 5, 0.89, 3, 0.32, 0.88),
    ("K0", 2, 5, 0.90, 4, 0.30, 0.89),
    ("K0", 3, 4, 0.91, 5, 0.28, 0.90),
    ("K1", 1, 5, 0.86, 5, 0.40, 0.85),
    ("K1", 2, 5, 0.87, NAN, 0.38, 0.86),
    ("K1", 3, 5, 0.91, 7, 0.30, 0.90),
]


def _summaries(rows: list[tuple] = ROWS) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def _with_variant(variant: str, accuracy_offset: float) -> list[tuple]:
    """The K0 rows under another variant id, with a shifted test accuracy."""
    return [
        (variant, *row[1:6], row[6] + accuracy_offset) for row in ROWS if row[0] == "K0"
    ]


def test_aggregate_by_variant_test_accuracy() -> None:
    """Mean, median, sample standard deviation, minimum, maximum, range and diff to K0."""
    result = aggregate_by_variant(_summaries())

    k0 = result.loc["K0"]
    assert k0["test_accuracy_mean"] == pytest.approx(0.89)
    assert k0["test_accuracy_median"] == pytest.approx(0.89)
    assert k0["test_accuracy_std"] == pytest.approx(0.01)
    assert k0["test_accuracy_min"] == pytest.approx(0.88)
    assert k0["test_accuracy_max"] == pytest.approx(0.90)
    assert k0["test_accuracy_range"] == pytest.approx(0.02)
    assert k0["test_accuracy_diff_to_k0"] == pytest.approx(0.0)

    k1 = result.loc["K1"]
    assert k1["test_accuracy_mean"] == pytest.approx(0.87)
    # The middle value of 0.85, 0.86 and 0.90, below the mean.
    assert k1["test_accuracy_median"] == pytest.approx(0.86)
    # Squared deviations 0.0004 + 0.0001 + 0.0009, divided by n - 1 = 2.
    assert k1["test_accuracy_std"] == pytest.approx(math.sqrt(0.0007))
    assert k1["test_accuracy_range"] == pytest.approx(0.05)
    assert k1["test_accuracy_diff_to_k0"] == pytest.approx(-0.02)


def test_aggregate_by_variant_learning_speed_skips_runs_without_target() -> None:
    """The mean only counts runs that reached the target, and says how many."""
    result = aggregate_by_variant(_summaries())

    assert result.loc["K0", "epochs_to_target_mean"] == pytest.approx(4.0)
    assert result.loc["K0", "runs_reaching_target"] == 3
    # (5 + 7) / 2: seed 2 never reached the target and doesn't count.
    assert result.loc["K1", "epochs_to_target_mean"] == pytest.approx(6.0)
    assert result.loc["K1", "runs_reaching_target"] == 2
    assert result.loc["K1", "runs"] == 3


def test_aggregate_by_variant_sorts_by_number() -> None:
    """K10 comes after K2, not after K1 as in text order."""
    rows = _with_variant("K10", 0.0) + _with_variant("K2", 0.0) + ROWS

    result = aggregate_by_variant(_summaries(rows))

    assert result.index.tolist() == ["K0", "K1", "K2", "K10"]


def test_compare_initializations_he_minus_xavier() -> None:
    """K0 is ReLU with He, K1 is ReLU with Xavier."""
    result = compare_initializations(aggregate_by_variant(_summaries()))

    relu = result.loc["ReLU"]
    assert relu["he_variant"] == "K0"
    assert relu["xavier_variant"] == "K1"
    assert relu["he_test_accuracy_mean"] == pytest.approx(0.89)
    assert relu["xavier_test_accuracy_mean"] == pytest.approx(0.87)
    assert relu["test_accuracy_he_minus_xavier"] == pytest.approx(0.02)
    # He reaches the target 2 epochs earlier.
    assert relu["epochs_to_target_he_minus_xavier"] == pytest.approx(-2.0)
    assert relu["he_runs_reaching_target"] == 3
    assert relu["xavier_runs_reaching_target"] == 2


def test_compare_initializations_skips_incomplete_pairs() -> None:
    """Sigmoid needs K2 and K3. With only K2, it is left out."""
    rows = ROWS + _with_variant("K2", -0.05)

    result = compare_initializations(aggregate_by_variant(_summaries(rows)))

    assert result.index.tolist() == ["ReLU"]


def test_compare_initializations_without_pairs_is_empty() -> None:
    """With only K0, as in the pilot, the table is empty but keeps its columns."""
    only_k0 = [row for row in ROWS if row[0] == "K0"]

    result = compare_initializations(aggregate_by_variant(_summaries(only_k0)))

    assert result.empty
    assert result.index.name == "activation"
    assert result.columns.tolist() == INITIALIZATION_COLUMNS[1:]


def test_aggregate_results_saves_both_tables(tmp_path: Path) -> None:
    """Reads `summary.csv` and writes both tables next to it as CSV and Markdown."""
    summary_path = summary_csv_path(ExperimentType.MAIN, output_dir=tmp_path)
    summary_path.parent.mkdir(parents=True)
    _summaries().to_csv(summary_path, index=False)

    results = aggregate_results(ExperimentType.MAIN, output_dir=tmp_path)

    folder = experiment_output_dir(ExperimentType.MAIN, output_dir=tmp_path)
    assert sorted(path.name for path in folder.iterdir()) == [
        "by_variant.csv",
        "by_variant.md",
        "initializations.csv",
        "initializations.md",
        "summary.csv",
    ]

    by_variant = read_csv_dataframe(folder / "by_variant.csv").set_index("variant")
    pd.testing.assert_frame_equal(by_variant, results.by_variant)

    markdown = (folder / "by_variant.md").read_text()
    assert "-0.0200" in markdown  # diff of K1 to K0, rounded to 4 decimals
    assert "3.0000" not in markdown  # counts stay integers
    assert "ReLU" in (folder / "initializations.md").read_text()

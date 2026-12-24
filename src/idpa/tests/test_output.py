from dataclasses import fields
from pathlib import Path

import pytest

from idpa.experiments.shared.output import (
    EpochResult,
    ExperimentType,
    RunResult,
    RunSummary,
    experiment_output_dir,
    remove_run_summary,
    replace_run_summary,
    run_csv_path,
    save_run_epochs,
    save_run_result,
    save_run_summaries,
    summary_csv_path,
)
from idpa.experiments.shared.output.results import load_run_epochs, model_path
from idpa.lib.files import read_csv, read_csv_dataframe


def _sample_epochs(variant: str = "K0", seed: int = 42) -> list[EpochResult]:
    return [
        EpochResult(
            variant=variant,
            seed=seed,
            epoch_index=1,
            train_loss=0.85,
            train_accuracy=0.72,
            validation_loss=0.70,
            validation_accuracy=0.78,
            time_s=1.1,
        ),
        EpochResult(
            variant=variant,
            seed=seed,
            epoch_index=2,
            train_loss=0.45,
            train_accuracy=0.84,
            validation_loss=0.40,
            validation_accuracy=0.86,
            time_s=1.0,
        ),
        EpochResult(
            variant=variant,
            seed=seed,
            epoch_index=3,
            train_loss=0.30,
            train_accuracy=0.90,
            validation_loss=0.35,
            validation_accuracy=0.91,
            time_s=1.2,
        ),
    ]


def test_dataclass_fieldnames_match_expected_schema() -> None:
    assert tuple(f.name for f in fields(EpochResult)) == (
        "variant",
        "seed",
        "epoch_index",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "time_s",
    )
    assert tuple(f.name for f in fields(RunSummary)) == (
        "variant",
        "seed",
        "best_validation_epoch",
        "best_validation_accuracy",
        "epochs_to_target_validation",
        "test_loss",
        "test_accuracy",
    )


def test_path_helpers(tmp_path: Path) -> None:
    assert (
        experiment_output_dir(ExperimentType.MAIN, output_dir=tmp_path)
        == tmp_path / "main"
    )
    assert (
        summary_csv_path(ExperimentType.PILOT, output_dir=tmp_path)
        == tmp_path / "pilot" / "summary.csv"
    )
    assert (
        summary_csv_path(
            ExperimentType.PILOT, output_dir=tmp_path, filename="custom.csv"
        )
        == tmp_path / "pilot" / "custom.csv"
    )

    # Fixed names without a timestamp, so a later step finds the files again.
    assert (
        run_csv_path(ExperimentType.MAIN, "K0", 7, output_dir=tmp_path)
        == tmp_path / "main" / "K0_seed-7.csv"
    )
    assert (
        model_path(ExperimentType.MAIN, "K0", 7, output_dir=tmp_path)
        == tmp_path / "main" / "K0_seed-7.pt"
    )


def test_run_summary_from_epochs() -> None:
    epochs = _sample_epochs()
    summary = RunSummary.from_epochs(
        variant="K0",
        seed=42,
        epochs=epochs,
        test_loss=0.32,
        test_accuracy=0.90,
        target_validation_accuracy=0.85,
    )

    assert summary == RunSummary(
        variant="K0",
        seed=42,
        best_validation_epoch=3,
        best_validation_accuracy=0.91,
        epochs_to_target_validation=2,
        test_loss=0.32,
        test_accuracy=0.90,
    )


def test_run_summary_from_epochs_target_not_reached() -> None:
    summary = RunSummary.from_epochs(
        variant="K0",
        seed=42,
        epochs=_sample_epochs(),
        test_loss=0.32,
        test_accuracy=0.90,
        target_validation_accuracy=0.99,
    )
    assert summary.epochs_to_target_validation is None


def test_run_summary_from_empty_epochs_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        RunSummary.from_epochs(
            variant="K0",
            seed=42,
            epochs=[],
            test_loss=0.5,
            test_accuracy=0.5,
        )


def test_save_run_result_writes_run_csv_and_summary_row(tmp_path: Path) -> None:
    epochs_1 = _sample_epochs(variant="K0", seed=1)
    summary_1 = RunSummary.from_epochs(
        "K0",
        1,
        epochs_1,
        test_loss=0.31,
        test_accuracy=0.90,
        target_validation_accuracy=0.85,
    )
    run_1 = RunResult(config="K0", seed=1, epochs=epochs_1, summary=summary_1)

    epochs_2 = _sample_epochs(variant="K1", seed=2)
    summary_2 = RunSummary.from_epochs(
        "K1",
        2,
        epochs_2,
        test_loss=0.40,
        test_accuracy=0.87,
        target_validation_accuracy=0.95,
    )
    run_2 = RunResult(config="K1", seed=2, epochs=epochs_2, summary=summary_2)

    paths_1 = save_run_result(run_1, ExperimentType.MAIN, output_dir=tmp_path)
    paths_2 = save_run_result(run_2, ExperimentType.MAIN, output_dir=tmp_path)

    assert paths_1.run_csv == tmp_path / "main" / "K0_seed-1.csv"
    assert paths_2.run_csv == tmp_path / "main" / "K1_seed-2.csv"
    assert (
        paths_1.summary_csv == paths_2.summary_csv == tmp_path / "main" / "summary.csv"
    )

    run_rows = read_csv(paths_1.run_csv)
    assert len(run_rows) == 3
    assert list(run_rows[0].keys()) == [f.name for f in fields(EpochResult)]
    assert run_rows[0]["variant"] == "K0"
    assert run_rows[0]["seed"] == "1"
    assert run_rows[2]["validation_accuracy"] == "0.91"

    summary_rows = read_csv(paths_1.summary_csv)
    assert len(summary_rows) == 2
    assert list(summary_rows[0].keys()) == [f.name for f in fields(RunSummary)]
    assert summary_rows[0]["variant"] == "K0"
    assert summary_rows[0]["epochs_to_target_validation"] == "2"
    assert summary_rows[1]["variant"] == "K1"
    assert summary_rows[1]["epochs_to_target_validation"] == ""


def test_save_run_summaries_batch(tmp_path: Path) -> None:
    path = tmp_path / "pilot" / "summary.csv"
    summary = RunSummary("K0", 1, 3, 0.91, 2, 0.32, 0.90)

    save_run_summaries([summary], path)

    rows = read_csv(path)
    assert len(rows) == 1
    assert rows[0]["best_validation_epoch"] == "3"
    assert rows[0]["test_accuracy"] == "0.9"

    df = read_csv_dataframe(path)
    assert len(df) == 1
    assert df.loc[0, "best_validation_epoch"] == 3
    assert df.loc[0, "test_accuracy"] == pytest.approx(0.9)


def test_load_run_epochs_round_trip(tmp_path: Path) -> None:
    """Reading a saved epoch CSV gives back the same values with the right types."""
    epochs = _sample_epochs()
    path = save_run_epochs(epochs, tmp_path / "K0_seed-42.csv")

    assert load_run_epochs(path) == epochs


def _summary(variant: str, seed: int, test_accuracy: float) -> RunSummary:
    return RunSummary.from_epochs(
        variant,
        seed,
        _sample_epochs(variant, seed),
        test_loss=0.3,
        test_accuracy=test_accuracy,
    )


def test_replace_run_summary_replaces_only_the_same_run(tmp_path: Path) -> None:
    """Same variant and seed replace the row. Other runs keep their rows."""
    path = tmp_path / "summary.csv"
    replace_run_summary(_summary("K0", 1, 0.80), path)
    replace_run_summary(_summary("K0", 2, 0.81), path)
    replace_run_summary(_summary("K1", 1, 0.82), path)

    replace_run_summary(_summary("K0", 1, 0.90), path)

    rows = read_csv(path)
    by_run = {(row["variant"], row["seed"]): row["test_accuracy"] for row in rows}
    assert len(rows) == 3
    assert by_run == {("K0", "2"): "0.81", ("K1", "1"): "0.82", ("K0", "1"): "0.9"}
    # The empty learning speed survives the rewrite of the other rows.
    assert all(row["epochs_to_target_validation"] == "" for row in rows)


def test_remove_run_summary(tmp_path: Path) -> None:
    """Removes only the matching row, and deletes the file once it is empty."""
    path = tmp_path / "summary.csv"
    remove_run_summary("K0", 1, path)  # no file yet: nothing happens
    assert not path.exists()

    replace_run_summary(_summary("K0", 1, 0.80), path)
    replace_run_summary(_summary("K1", 1, 0.82), path)

    remove_run_summary("K0", 1, path)
    assert [row["variant"] for row in read_csv(path)] == ["K1"]

    remove_run_summary("K1", 1, path)
    assert not path.exists()

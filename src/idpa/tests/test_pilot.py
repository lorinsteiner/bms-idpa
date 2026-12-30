from pathlib import Path

import pytest
import torch

from idpa.experiments import run_pilot
from idpa.experiments.shared import evaluation
from idpa.experiments.shared.random import seeds

CPU = torch.device("cpu")


def test_pilot_trains_every_seed_without_the_test_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each seed leaves its run files, the diagrams are shared, and nothing is tested."""

    def fail() -> None:
        pytest.fail("The pilot must not load the test set.")

    monkeypatch.setattr(evaluation, "create_test_loader", fail)

    run_pilot(CPU, epochs=1, output_dir=tmp_path)

    run_files = {
        f"K0_seed-{seed}{suffix}"
        for seed in seeds
        for suffix in (".csv", "_batches.csv", ".pt", "_metadata.json", ".done")
    }
    # No summary.csv: its rows need test values.
    assert {path.name for path in (tmp_path / "pilot").iterdir()} == run_files | {
        "K0_learning_curves.svg",
        "K0_learning_curves.png",
        "K0_most_changed_batches.svg",
        "K0_most_changed_batches.png",
    }

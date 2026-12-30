from pathlib import Path

import pytest
import torch

from idpa.experiments import run_smoke_test
from idpa.experiments.shared.random import seeds
from idpa.lib.files import read_csv

CPU = torch.device("cpu")
RUN_NAME = f"K0_seed-{seeds[0]}"


@pytest.fixture(scope="module")
def smoke_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Output folders of two complete smoke tests with the same seed."""
    folders = []
    for name in ("first", "second"):
        output_dir = tmp_path_factory.mktemp(name)
        run_smoke_test(CPU, epochs=1, output_dir=output_dir)
        folders.append(output_dir / "smoke-test")
    return folders[0], folders[1]


def test_smoke_test_writes_output_of_every_step(smoke_dirs: tuple[Path, Path]) -> None:
    """Training, test evaluation, aggregation and plotting each leave their files.

    With only K0 there is no He and Xavier pair, so no `initializations` files.
    """
    assert {path.name for path in smoke_dirs[0].iterdir()} == {
        f"{RUN_NAME}.csv",
        f"{RUN_NAME}_batches.csv",
        f"{RUN_NAME}.pt",
        f"{RUN_NAME}_metadata.json",
        f"{RUN_NAME}.done",
        f"{RUN_NAME}_learning_curves.svg",
        f"{RUN_NAME}_learning_curves.png",
        f"{RUN_NAME}_most_changed_batches.svg",
        f"{RUN_NAME}_most_changed_batches.png",
        "summary.csv",
        "by_variant.csv",
        "by_variant.md",
    }


def test_same_seed_gives_identical_epochs(smoke_dirs: tuple[Path, Path]) -> None:
    """Every epoch value is identical, except the measured time."""
    first, second = (read_csv(folder / f"{RUN_NAME}.csv") for folder in smoke_dirs)
    for row in first + second:
        del row["time_s"]

    assert first == second


def test_same_seed_gives_identical_weights(smoke_dirs: tuple[Path, Path]) -> None:
    first, second = (torch.load(folder / f"{RUN_NAME}.pt") for folder in smoke_dirs)

    assert first.keys() == second.keys()
    for name, tensor in first.items():
        assert torch.equal(tensor, second[name])


@pytest.mark.parametrize(
    "filename", [f"{RUN_NAME}_batches.csv", "summary.csv", "by_variant.csv"]
)
def test_same_seed_gives_identical_files(
    smoke_dirs: tuple[Path, Path], filename: str
) -> None:
    """Batch values, test metrics and their aggregation are identical, byte for byte."""
    first, second = (folder / filename for folder in smoke_dirs)

    assert first.read_bytes() == second.read_bytes()

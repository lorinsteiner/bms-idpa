from pathlib import Path

import pytest

from idpa.experiments.shared import settings
from idpa.experiments.shared.output import ExperimentType
from idpa.experiments.shared.settings import DeviceType, init_settings
from idpa.experiments.shared.training import TrainedRun, train_and_save, train_run

if not hasattr(settings, "DEVICE"):
    init_settings(DeviceType.CPU)

from idpa.experiments.shared.variants import variants

EPOCHS = 2


@pytest.fixture(scope="session")
def output_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temporary output folder, so tests never write into the real `output/`."""
    return tmp_path_factory.mktemp("output")


@pytest.fixture(scope="session")
def k0_runs(output_dir: Path) -> tuple[TrainedRun, TrainedRun]:
    """Train K0 with seed 1 twice: once saved, once only trained.

    Session scope, so the training and evaluation tests share one training.
    """
    first = train_and_save(
        variants[0], "K0", 1, EPOCHS, ExperimentType.PILOT, output_dir
    )
    second = train_run(variants[0], "K0", 1, EPOCHS)
    return first, second

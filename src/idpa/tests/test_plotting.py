from pathlib import Path

import pytest

from idpa.experiments.shared.output import BatchResult, EpochResult
from idpa.experiments.shared.plotting import (
    learning_curves_figure,
    save_learning_curves,
)

EPOCHS = [
    EpochResult("K0", 1, 1, 0.6, 0.7, 0.5, 0.8, 1.0),
    EpochResult("K0", 1, 2, 0.4, 0.8, 0.3, 0.9, 1.0),
]
# Two batches per epoch.
BATCHES = [
    BatchResult("K0", 1, 1, 1, 0.8, 0.6),
    BatchResult("K0", 1, 1, 2, 0.4, 0.8),
    BatchResult("K0", 1, 2, 1, 0.5, 0.7),
    BatchResult("K0", 1, 2, 2, 0.3, 0.9),
]


def test_learning_curves_place_batches_and_validation_on_one_epoch_axis() -> None:
    """The last batch of an epoch and its validation share the same x position."""
    figure = learning_curves_figure(EPOCHS, BATCHES)

    for axes in figure.axes:
        training, validation = axes.get_lines()
        assert list(training.get_xdata()) == [0.5, 1.0, 1.5, 2.0]
        assert list(validation.get_xdata()) == [1, 2]


def test_learning_curves_show_smoothed_training_and_raw_validation() -> None:
    """Training is a moving average, validation shows the measured values."""
    loss, accuracy = learning_curves_figure(EPOCHS, BATCHES).axes

    # Fewer batches than the window: each point averages all batches so far.
    assert list(loss.get_lines()[0].get_ydata()) == pytest.approx(
        [0.8, 0.6, 1.7 / 3, 0.5]
    )
    assert list(loss.get_lines()[1].get_ydata()) == [0.5, 0.3]
    assert list(accuracy.get_lines()[1].get_ydata()) == [0.8, 0.9]


def test_save_learning_curves_writes_png(tmp_path: Path) -> None:
    path = save_learning_curves(EPOCHS, BATCHES, tmp_path / "new" / "curves.png")

    assert path.read_bytes().startswith(b"\x89PNG")

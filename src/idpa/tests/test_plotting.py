from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from idpa.experiments.shared.output import BatchResult, EpochResult
from idpa.experiments.shared.plotting import (
    epoch_with_most_change,
    learning_curves_figure,
    most_changed_batches_figure,
    save_figure,
    save_learning_curves,
    save_most_changed_batches,
    stretch_with_most_change,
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


# Matplotlib types line data as ArrayLike, which cannot be indexed or iterated.
def x_values(line: Line2D) -> list[float]:
    return np.asarray(line.get_xdata()).tolist()


def y_values(line: Line2D) -> list[float]:
    return np.asarray(line.get_ydata()).tolist()


def test_learning_curves_place_batches_and_validation_on_one_epoch_axis() -> None:
    """The last batch of an epoch and its validation share the same x position."""
    figure = learning_curves_figure(EPOCHS, BATCHES)

    for axes in figure.axes:
        training, validation = axes.get_lines()
        assert x_values(training) == [0.5, 1.0, 1.5, 2.0]
        assert x_values(validation) == [1, 2]


def test_learning_curves_show_smoothed_training_and_raw_validation() -> None:
    """Training is a moving average, validation shows the measured values."""
    loss, accuracy = learning_curves_figure(EPOCHS, BATCHES).axes

    # Fewer batches than the window: each point averages all batches so far.
    assert y_values(loss.get_lines()[0]) == pytest.approx([0.8, 0.6, 1.7 / 3, 0.5])
    assert y_values(loss.get_lines()[1]) == [0.5, 0.3]
    assert y_values(accuracy.get_lines()[1]) == [0.8, 0.9]


def assert_svg_and_png(paths: list[Path], base_path: Path) -> None:
    """The paths are one real SVG and one real PNG, named after the base path."""
    svg, png = paths
    assert svg == base_path.with_name(f"{base_path.name}.svg")
    assert png == base_path.with_name(f"{base_path.name}.png")
    assert "<svg" in svg.read_text(encoding="utf-8")
    assert png.read_bytes().startswith(b"\x89PNG")


def test_save_figure_keeps_dots_in_the_name(tmp_path: Path) -> None:
    """A dot in the name is not a file extension, so nothing is cut off."""
    base_path = tmp_path / "rate_0.1"

    assert_svg_and_png(save_figure(Figure(), base_path), base_path)


def test_save_learning_curves_writes_svg_and_png(tmp_path: Path) -> None:
    base_path = tmp_path / "new" / "curves"

    assert_svg_and_png(save_learning_curves(EPOCHS, BATCHES, base_path), base_path)


def batches_with_losses(*epochs: list[float]) -> list[BatchResult]:
    """Batches of one run from the training losses of each epoch."""
    return [
        BatchResult("K0", 1, epoch_index, batch_index, loss, 0.5)
        for epoch_index, losses in enumerate(epochs, start=1)
        for batch_index, loss in enumerate(losses, start=1)
    ]


@pytest.mark.parametrize(
    ("epochs", "expected"),
    [
        pytest.param([[2.0, 1.0], [1.0, 0.9]], 1, id="learns early"),
        pytest.param([[2.3, 2.2], [2.2, 0.5], [0.5, 0.4]], 2, id="learns late"),
        pytest.param([[1.0, 0.9], [0.9, 3.0]], 2, id="loss rises"),
        pytest.param([[1.0, 9.0, 9.0, 1.0], [1.0, 1.0, 0.5, 0.5]], 1, id="spike"),
        pytest.param([[1.0, 1.0], [1.0, 1.0]], 1, id="tie"),
        pytest.param(
            [[1.0] * 60 + [0.8] * 60, [5.0] + [0.8] * 119], 1, id="one noisy batch"
        ),
    ],
)
def test_epoch_with_most_change_has_largest_range_of_smoothed_loss(
    epochs: list[list[float]], expected: int
) -> None:
    assert epoch_with_most_change(batches_with_losses(*epochs)) == expected


@pytest.mark.parametrize(
    ("losses", "expected"),
    [
        pytest.param([2.0] + [0.5] * 599, (1, 200), id="change at the start"),
        # The average falls from batch 300 to batch 350.
        pytest.param([2.0] * 300 + [0.5] * 300, (226, 425), id="change in the middle"),
        pytest.param([2.0] * 550 + [0.5] * 50, (401, 600), id="change at the end"),
        pytest.param([2.0, 1.0, 0.5], (1, 3), id="short epoch"),
    ],
)
def test_stretch_with_most_change_contains_the_change(
    losses: list[float], expected: tuple[int, int]
) -> None:
    batches = batches_with_losses(losses)

    assert stretch_with_most_change(batches, epoch_index=1) == expected


def test_most_changed_batches_are_the_stretch_with_most_change() -> None:
    """The change is in epoch 2, so batch indexes and positions in the run differ."""
    late = [2.0] * 300 + [0.5] * 300
    figure = most_changed_batches_figure(batches_with_losses([2.0] * 600, late))

    raw, smoothed = figure.axes[0].get_lines()
    assert x_values(raw) == list(range(226, 426))
    assert y_values(raw) == late[225:425]
    assert (y_values(smoothed)[0], y_values(smoothed)[-1]) == (2.0, 0.5)
    assert "epoch 2, batches 226 to 425" in figure.get_suptitle()


def test_most_changed_batches_come_from_one_epoch() -> None:
    """Epoch 1 changes most. Its raw values and their moving average are drawn."""
    figure = most_changed_batches_figure(BATCHES)
    loss, accuracy = figure.axes

    for axes in (loss, accuracy):
        for line in axes.get_lines():
            assert x_values(line) == [1, 2]
    assert y_values(loss.get_lines()[0]) == [0.8, 0.4]
    assert y_values(loss.get_lines()[1]) == pytest.approx([0.8, 0.6])
    assert y_values(accuracy.get_lines()[0]) == [0.6, 0.8]
    assert "epoch 1" in figure.get_suptitle()


def test_save_most_changed_batches_writes_svg_and_png(tmp_path: Path) -> None:
    base_path = tmp_path / "new" / "batches"

    assert_svg_and_png(save_most_changed_batches(BATCHES, base_path), base_path)

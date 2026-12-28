from pathlib import Path

import pytest

from idpa.experiments.shared.output import BatchResult, EpochResult
from idpa.experiments.shared.plotting import (
    epoch_with_most_change,
    learning_curves_figure,
    most_changed_batches_figure,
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
    assert list(raw.get_xdata()) == list(range(226, 426))
    assert list(raw.get_ydata()) == late[225:425]
    assert (smoothed.get_ydata()[0], smoothed.get_ydata()[-1]) == (2.0, 0.5)
    assert "epoch 2, batches 226 to 425" in figure.get_suptitle()


def test_most_changed_batches_come_from_one_epoch() -> None:
    """Epoch 1 changes most. Its raw values and their moving average are drawn."""
    figure = most_changed_batches_figure(BATCHES)
    loss, accuracy = figure.axes

    for axes in (loss, accuracy):
        for line in axes.get_lines():
            assert list(line.get_xdata()) == [1, 2]
    assert list(loss.get_lines()[0].get_ydata()) == [0.8, 0.4]
    assert list(loss.get_lines()[1].get_ydata()) == pytest.approx([0.8, 0.6])
    assert list(accuracy.get_lines()[0].get_ydata()) == [0.6, 0.8]
    assert "epoch 1" in figure.get_suptitle()


def test_save_most_changed_batches_writes_svg(tmp_path: Path) -> None:
    path = save_most_changed_batches(BATCHES, tmp_path / "new" / "batches.svg")

    assert "<svg" in path.read_text()

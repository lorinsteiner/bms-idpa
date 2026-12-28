"""Draw diagrams from the results of a run."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    PercentFormatter,
)

from idpa.experiments.shared.output import BatchResult, EpochResult
from idpa.lib.files import ensure_dir

# Single batches are noisy, so the training line is a moving average over the last batches.
SMOOTHING_WINDOW = 50

TRAINING_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e4e4e4"


def learning_curves_figure(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult]
) -> Figure:
    """Loss and accuracy of one run over its epochs, in two panels.

    Training is drawn per batch and smoothed, validation once at the end of each
    epoch. The last batch of epoch 1 is at x = 1, like the validation of epoch 1.
    """
    batches_per_epoch = max(batch.batch_index for batch in batches)
    batch_x = [
        batch.epoch_index - 1 + batch.batch_index / batches_per_epoch
        for batch in batches
    ]
    epoch_x = [epoch.epoch_index for epoch in epochs]

    # Figure instead of pyplot: no window and no global state.
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    loss_axes, accuracy_axes = figure.subplots(1, 2)

    panels = [
        (
            loss_axes,
            "Loss (logarithmic)",
            [batch.train_loss for batch in batches],
            [epoch.validation_loss for epoch in epochs],
        ),
        (
            accuracy_axes,
            "Accuracy",
            [batch.train_accuracy for batch in batches],
            [epoch.validation_accuracy for epoch in epochs],
        ),
    ]
    for axes, title, training, validation in panels:
        smoothed = pd.Series(training).rolling(SMOOTHING_WINDOW, min_periods=1).mean()
        axes.plot(
            batch_x,
            smoothed,
            color=TRAINING_COLOR,
            linewidth=1.2,
            label=f"Training (moving average, {SMOOTHING_WINDOW} batches)",
        )
        axes.plot(
            epoch_x,
            validation,
            color=VALIDATION_COLOR,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label="Validation (end of epoch)",
        )
        axes.set_title(title, loc="left", color=TEXT_COLOR)
        axes.set_xlabel("Epoch", color=MUTED_TEXT_COLOR)
        axes.set_xlim(0, len(epochs) * 1.02)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.grid(color=GRID_COLOR, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(colors=MUTED_TEXT_COLOR, length=0)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.spines["bottom"].set_color(GRID_COLOR)

    # The loss falls steeply in the first batches. A linear axis would squash the rest.
    loss_axes.set_yscale("log")
    loss_axes.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    loss_axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    loss_axes.yaxis.set_minor_formatter(NullFormatter())
    loss_axes.tick_params(which="minor", length=0)

    accuracy_axes.set_ylim(0, 1)
    accuracy_axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    figure.suptitle(
        f"{epochs[0].variant}, seed {epochs[0].seed}", color=TEXT_COLOR, fontsize=13
    )
    figure.legend(
        *loss_axes.get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=TEXT_COLOR,
    )

    return figure


def save_learning_curves(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult], path: Path
) -> Path:
    """Draw the learning curves of one run and save them as an image at `path`."""
    ensure_dir(path.parent)
    learning_curves_figure(epochs, batches).savefig(path, dpi=500)
    return path

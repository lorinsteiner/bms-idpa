"""Draw diagrams from the results of a run."""

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    PercentFormatter,
)

from idpa.experiments.shared.output import BatchResult, EpochResult
from idpa.lib.files import ensure_dir

# Every diagram is saved once in each of these formats. Matplotlib supports others too,
# for example "pdf".
FIGURE_FORMATS = ("svg", "png")

# Resolution of pixel formats such as PNG. Vector formats stay sharp at any size.
FIGURE_DPI = 1000

# Single batches are noisy, so the training line is a moving average over the last batches.
SMOOTHING_WINDOW = 50

# With several seeds in one diagram, the noise of 50 batches is larger than the
# difference between the seeds, and the training lines would hide each other.
SEEDS_SMOOTHING_WINDOW = 500

# Number of batches the diagram of the most changed batches shows.
ZOOM_BATCHES = 200

TRAINING_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"
# One color and marker per seed, in the order of `seeds`. The markers keep the seeds
# apart for color-blind readers and in black and white.
SEED_STYLES = (
    ("#257de0", "o"),
    ("#f47230", "s"),
    ("#00b894", "^"),
    ("#f2a600", "D"),
    ("#ee7fac", "v"),
)
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e4e4e4"


def _smooth(values: Sequence[float], window: int = SMOOTHING_WINDOW) -> pd.Series:
    return pd.Series(values).rolling(window, min_periods=1).mean()


def _epoch_positions(batches: Sequence[BatchResult]) -> list[float]:
    """Position of each batch of one run on the epoch axis.

    The last batch of epoch 1 is at 1, like the validation of epoch 1.
    """
    batches_per_epoch = max(batch.batch_index for batch in batches)
    return [
        batch.epoch_index - 1 + batch.batch_index / batches_per_epoch
        for batch in batches
    ]


def _style_axes(axes: Axes, title: str, x_label: str) -> None:
    axes.set_title(title, loc="left", color=TEXT_COLOR)
    axes.set_xlabel(x_label, color=MUTED_TEXT_COLOR)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_TEXT_COLOR, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID_COLOR)


def _scale_loss_and_accuracy(loss_axes: Axes, accuracy_axes: Axes) -> None:
    # The loss falls steeply in the first batches. A linear axis would squash the rest.
    loss_axes.set_yscale("log")
    loss_axes.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    loss_axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    loss_axes.yaxis.set_minor_formatter(NullFormatter())
    loss_axes.tick_params(which="minor", length=0)

    accuracy_axes.set_ylim(0, 1)
    accuracy_axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))


def _add_title_and_legend(figure: Figure, title: str) -> None:
    figure.suptitle(title, color=TEXT_COLOR, fontsize=13)
    figure.legend(
        *figure.axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=TEXT_COLOR,
    )


def _add_title_and_seed_legend(
    figure: Figure,
    title: str,
    seeds: Sequence[int],
    line_styles: Sequence[Line2D],
    *,
    show_markers: bool,
) -> None:
    """Title and a legend with the color of every seed, then the kinds of lines."""
    figure.suptitle(title, color=TEXT_COLOR, fontsize=13)
    seed_handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker if show_markers else None,
            linewidth=2,
            label=f"Seed {seed}",
        )
        for seed, (color, marker) in zip(seeds, SEED_STYLES, strict=False)
    ]
    figure.legend(
        handles=[*seed_handles, *line_styles],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        labelcolor=TEXT_COLOR,
    )


def save_figure(figure: Figure, base_path: Path) -> list[Path]:
    """Save a figure in every format of `FIGURE_FORMATS` and return the paths.

    `base_path` has no file extension. Each format adds its own.
    """
    ensure_dir(base_path.parent)
    paths = []
    for file_format in FIGURE_FORMATS:
        # Not `with_suffix`: it would cut off a name that contains a dot.
        path = base_path.with_name(f"{base_path.name}.{file_format}")
        figure.savefig(path, format=file_format, dpi=FIGURE_DPI)
        paths.append(path)
    return paths


def learning_curves_figure(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult]
) -> Figure:
    """Loss and accuracy of one run over its epochs, in two panels.

    Training is drawn per batch and smoothed, validation once at the end of each
    epoch. The last batch of epoch 1 is at x = 1, like the validation of epoch 1.
    """
    batch_x = _epoch_positions(batches)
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
        axes.plot(
            batch_x,
            _smooth(training),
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
        _style_axes(axes, title, "Epoch")
        axes.set_xlim(0, len(epochs) * 1.02)

    _scale_loss_and_accuracy(loss_axes, accuracy_axes)
    _add_title_and_legend(figure, f"{epochs[0].variant}, seed {epochs[0].seed}")

    return figure


def save_learning_curves(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult], base_path: Path
) -> list[Path]:
    """Draw the learning curves of one run and save them with `save_figure`."""
    return save_figure(learning_curves_figure(epochs, batches), base_path)


def epoch_with_most_change(batches: Sequence[BatchResult]) -> int:
    """Index of the epoch in which the smoothed training loss has the largest range.

    The range is the highest minus the lowest value, so a temporary spike counts too.
    On a tie, the earlier epoch wins.
    """
    # Smoothed over the whole run, so later epochs don't start with a single noisy batch.
    smoothed = _smooth([batch.train_loss for batch in batches])
    by_epoch = smoothed.groupby([batch.epoch_index for batch in batches])
    return int((by_epoch.max() - by_epoch.min()).idxmax())


def stretch_with_most_change(
    batches: Sequence[BatchResult], epoch_index: int
) -> tuple[int, int]:
    """First and last batch index of the `ZOOM_BATCHES` batches with the most change.

    Like for the epoch, change is the range of the smoothed training loss. A shorter
    epoch is returned as a whole.
    """
    smoothed = _smooth([batch.train_loss for batch in batches])
    in_epoch = pd.Series(
        {
            batch.batch_index: loss
            for batch, loss in zip(batches, smoothed, strict=True)
            if batch.epoch_index == epoch_index
        }
    )
    length = min(ZOOM_BATCHES, len(in_epoch))
    stretches = in_epoch.rolling(length)
    ranges = stretches.max() - stretches.min()

    # Every stretch that contains the whole change has the same range. The middle one
    # shows the change in the center instead of at the edge.
    last_batches = ranges.index[ranges == ranges.max()]
    last_batch = int(last_batches[len(last_batches) // 2])
    return last_batch - length + 1, last_batch


def most_changed_batches_figure(batches: Sequence[BatchResult]) -> Figure:
    """Training loss and accuracy where they change most, in the epoch with most change.

    Only the stretch of `ZOOM_BATCHES` batches with the most change is drawn.
    The raw batch values are faint, their moving average is drawn on top. The
    average runs over the whole run, so it matches the learning curves.
    """
    epoch_index = epoch_with_most_change(batches)
    first_batch, last_batch = stretch_with_most_change(batches, epoch_index)
    in_stretch = [
        batch.epoch_index == epoch_index
        and first_batch <= batch.batch_index <= last_batch
        for batch in batches
    ]
    batch_x = range(first_batch, last_batch + 1)

    figure = Figure(figsize=(10, 4.2), layout="constrained")
    loss_axes, accuracy_axes = figure.subplots(1, 2)

    panels = [
        (loss_axes, "Loss (logarithmic)", [batch.train_loss for batch in batches]),
        (accuracy_axes, "Accuracy", [batch.train_accuracy for batch in batches]),
    ]
    for axes, title, training in panels:
        axes.plot(
            batch_x,
            pd.Series(training)[in_stretch],
            color=TRAINING_COLOR,
            alpha=0.35,
            linewidth=1,
            label="Training (single batches)",
        )
        axes.plot(
            batch_x,
            _smooth(training)[in_stretch],
            color=TRAINING_COLOR,
            linewidth=2,
            label=f"Training (moving average, {SMOOTHING_WINDOW} batches)",
        )
        _style_axes(axes, title, f"Batch in epoch {epoch_index}")
        axes.set_xlim(first_batch - 1, last_batch + len(batch_x) * 0.02)

    _scale_loss_and_accuracy(loss_axes, accuracy_axes)
    _add_title_and_legend(
        figure,
        f"{batches[0].variant}, seed {batches[0].seed}, epoch {epoch_index}, "
        f"batches {first_batch} to {last_batch} (largest range of the smoothed loss)",
    )

    return figure


def save_most_changed_batches(
    batches: Sequence[BatchResult], base_path: Path
) -> list[Path]:
    """Draw the batches with the most change and save them with `save_figure`."""
    return save_figure(most_changed_batches_figure(batches), base_path)


def _split_by_seed[Row: (EpochResult, BatchResult)](
    rows: Sequence[Row],
) -> dict[int, list[Row]]:
    """The rows of each seed, in the order in which the seeds first appear."""
    by_seed: dict[int, list[Row]] = {}
    for row in rows:
        by_seed.setdefault(row.seed, []).append(row)
    if len(by_seed) > len(SEED_STYLES):
        raise ValueError(f"Only {len(SEED_STYLES)} seeds have a color.")
    return by_seed


def _seeds_learning_curves_figure(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult]
) -> Figure:
    """The learning curves of one configuration with all its seeds in one diagram.

    Like `learning_curves_figure`, but each seed has its own color. The panels
    are below each other and the training is smoothed more, so the seeds stay apart.
    The accuracy axis starts just
    below the lowest validation value, because the seeds differ by only a few percent.
    """
    epochs_by_seed = _split_by_seed(epochs)
    batches_by_seed = _split_by_seed(batches)

    figure = Figure(figsize=(12, 13), layout="constrained")
    loss_axes, accuracy_axes = figure.subplots(2, 1)

    for (seed, run_epochs), (color, marker) in zip(
        epochs_by_seed.items(), SEED_STYLES, strict=False
    ):
        run_batches = batches_by_seed[seed]
        batch_x = _epoch_positions(run_batches)
        epoch_x = [epoch.epoch_index for epoch in run_epochs]
        panels = [
            (
                loss_axes,
                [batch.train_loss for batch in run_batches],
                [epoch.validation_loss for epoch in run_epochs],
            ),
            (
                accuracy_axes,
                [batch.train_accuracy for batch in run_batches],
                [epoch.validation_accuracy for epoch in run_epochs],
            ),
        ]
        for axes, training, validation in panels:
            axes.plot(
                batch_x,
                _smooth(training, SEEDS_SMOOTHING_WINDOW),
                color=color,
                linewidth=0.9,
            )
            # Above the training lines of every seed.
            axes.plot(
                epoch_x,
                validation,
                color=color,
                linewidth=1.4,
                marker=marker,
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=3,
            )

    last_epoch = max(epoch.epoch_index for epoch in epochs)
    _style_axes(loss_axes, "Loss (logarithmic)", "Epoch")
    # At least 5 percentage points below the lowest validation value, in steps of 5.
    lowest = min(epoch.validation_accuracy for epoch in epochs)
    accuracy_start = max(0, math.floor(lowest * 20) - 1) / 20
    _style_axes(accuracy_axes, f"Accuracy (from {accuracy_start:.0%})", "Epoch")
    for axes in (loss_axes, accuracy_axes):
        axes.set_xlim(0, last_epoch * 1.02)
    _scale_loss_and_accuracy(loss_axes, accuracy_axes)
    accuracy_axes.set_ylim(accuracy_start, 1)
    _add_title_and_seed_legend(
        figure,
        f"{epochs[0].variant}, {len(epochs_by_seed)} seeds",
        list(epochs_by_seed),
        [
            Line2D(
                [],
                [],
                color=MUTED_TEXT_COLOR,
                linewidth=0.9,
                label=f"Training (moving average, {SEEDS_SMOOTHING_WINDOW} batches)",
            ),
            Line2D(
                [],
                [],
                color=MUTED_TEXT_COLOR,
                linewidth=1.4,
                marker="o",
                markersize=6,
                label="Validation (end of epoch)",
            ),
        ],
        show_markers=True,
    )

    return figure


def save_seeds_learning_curves(
    epochs: Sequence[EpochResult], batches: Sequence[BatchResult], base_path: Path
) -> list[Path]:
    """Draw the learning curves of all seeds and save them with `save_figure`."""
    return save_figure(_seeds_learning_curves_figure(epochs, batches), base_path)


def _mean_over_seeds(runs: Sequence[Sequence[BatchResult]]) -> list[BatchResult]:
    """One run whose batches hold the mean values of the same batches of all runs."""
    return [
        replace(
            same_batch[0],
            train_loss=fmean(batch.train_loss for batch in same_batch),
            train_accuracy=fmean(batch.train_accuracy for batch in same_batch),
        )
        for same_batch in zip(*runs, strict=True)
    ]


def _seeds_most_changed_batches_figure(batches: Sequence[BatchResult]) -> Figure:
    """The batches with the most change, with all seeds in one diagram.

    Every seed shows the same batches, so the lines are comparable. They are the
    batches in which the mean loss of all seeds changes most.
    """
    by_seed = _split_by_seed(batches)
    mean_run = _mean_over_seeds(list(by_seed.values()))
    epoch_index = epoch_with_most_change(mean_run)
    first_batch, last_batch = stretch_with_most_change(mean_run, epoch_index)
    batch_x = range(first_batch, last_batch + 1)

    figure = Figure(figsize=(12, 5.2), layout="constrained")
    loss_axes, accuracy_axes = figure.subplots(1, 2)

    for run_batches, (color, _) in zip(by_seed.values(), SEED_STYLES, strict=False):
        in_stretch = [
            batch.epoch_index == epoch_index
            and first_batch <= batch.batch_index <= last_batch
            for batch in run_batches
        ]
        panels = [
            (loss_axes, [batch.train_loss for batch in run_batches]),
            (accuracy_axes, [batch.train_accuracy for batch in run_batches]),
        ]
        for axes, training in panels:
            raw = pd.Series(training)[in_stretch]
            axes.plot(batch_x, raw, color=color, alpha=0.2, linewidth=0.8)
            axes.plot(
                batch_x,
                _smooth(training)[in_stretch],
                color=color,
                linewidth=2,
                zorder=3,
            )

    x_label = f"Batch in epoch {epoch_index}"
    _style_axes(loss_axes, "Loss (logarithmic)", x_label)
    _style_axes(accuracy_axes, "Accuracy", x_label)
    for axes in (loss_axes, accuracy_axes):
        axes.set_xlim(first_batch - 1, last_batch + len(batch_x) * 0.02)
    _scale_loss_and_accuracy(loss_axes, accuracy_axes)
    _add_title_and_seed_legend(
        figure,
        f"{batches[0].variant}, {len(by_seed)} seeds, epoch {epoch_index}, "
        f"batches {first_batch} to {last_batch} (largest range of the smoothed mean loss)",
        list(by_seed),
        [
            Line2D(
                [],
                [],
                color=MUTED_TEXT_COLOR,
                alpha=0.4,
                linewidth=0.8,
                label="Faint: training (single batches)",
            ),
            Line2D(
                [],
                [],
                color=MUTED_TEXT_COLOR,
                linewidth=2,
                label=f"Strong: training (moving average, {SMOOTHING_WINDOW} batches)",
            ),
        ],
        show_markers=False,
    )

    return figure


def save_seeds_most_changed_batches(
    batches: Sequence[BatchResult], base_path: Path
) -> list[Path]:
    """Draw the most changed batches of all seeds and save them with `save_figure`."""
    return save_figure(_seeds_most_changed_batches_figure(batches), base_path)

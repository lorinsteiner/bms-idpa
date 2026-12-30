import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from idpa.experiments.shared.dataset.loaders import BATCH_SIZE, create_training_loaders
from idpa.experiments.shared.metrics import Metrics, MetricsTracker, evaluate
from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    BatchResult,
    EpochResult,
    ExperimentType,
    batches_csv_path,
    remove_run_summary,
    run_csv_path,
    save_run_batches,
    save_run_epochs,
    summary_csv_path,
)
from idpa.experiments.shared.output.data import RunMetadata
from idpa.experiments.shared.output.results import (
    completion_marker_path,
    load_run_epochs,
    metadata_path,
    model_path,
    save_run_metadata,
)
from idpa.lib.ai.neuralnetwork.loss import loss_module
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.ai.neuralnetwork.optimization import build_optimizer
from idpa.lib.ai.neuralnetwork.variant import Variant
from idpa.lib.data.git import get_git_commit_hash


@dataclass(frozen=True)
class TrainedRun:
    """The trained model of one run and the results of its epochs and batches."""

    model: NeuralNetwork
    epochs: list[EpochResult]
    batches: list[BatchResult]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[Metrics, list[Metrics]]:
    """Train `model` for one epoch over `loader` and update its weights.

    Returns the metrics of the whole epoch and those of every single batch. Each
    batch is measured with the predictions made before its weight update, so the
    epoch values are running averages.
    """
    model.train()
    tracker = MetricsTracker()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs: torch.Tensor = model(images)
        batch_loss: torch.Tensor = loss_fn(outputs, labels)

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        tracker.update(batch_loss, outputs, labels)

    return tracker.result()


def train_run(
    variant: Variant,
    variant_id: str,
    seed: int,
    epochs: int,
    device: torch.device,
) -> TrainedRun:
    """Train one configuration with one seed for `epochs` epochs.

    After each epoch the model is evaluated on the validation set. `time_s` is the
    training time of the epoch only, without validation. The test set is not
    loaded at all. Nothing is saved here; use `train_and_save` for experiment runs.
    """
    loaders = create_training_loaders(seed)
    model = NeuralNetwork(variant, variant_id, seed).to(device)
    loss_fn = loss_module(variant.lossFunction)
    optimizer = build_optimizer(variant.optimization, model.parameters())

    results: list[EpochResult] = []
    batches: list[BatchResult] = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_metrics, batch_metrics = train_one_epoch(
            model, loaders.train, loss_fn, optimizer, device
        )
        time_s = time.perf_counter() - start

        validation_metrics = evaluate(model, loaders.validation, loss_fn, device)

        results.append(
            EpochResult(
                variant=variant_id,
                seed=seed,
                epoch_index=epoch,
                train_loss=train_metrics.loss,
                train_accuracy=train_metrics.accuracy,
                validation_loss=validation_metrics.loss,
                validation_accuracy=validation_metrics.accuracy,
                time_s=time_s,
            )
        )

        batches.extend(
            BatchResult(
                variant=variant_id,
                seed=seed,
                epoch_index=epoch,
                batch_index=batch_index,
                train_loss=batch.loss,
                train_accuracy=batch.accuracy,
            )
            for batch_index, batch in enumerate(batch_metrics, start=1)
        )

        print(f"{variant_id} epoch {epoch}: {validation_metrics.accuracy:.3f}")

    return TrainedRun(model=model, epochs=results, batches=batches)


def train_and_save(
    variant: Variant,
    variant_id: str,
    seed: int,
    epochs: int,
    experiment: ExperimentType,
    device: torch.device,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> TrainedRun:
    """Train one run and save epoch and batch CSVs, metadata and model weights.

    Capture the configuration, Git revision and UTC timestamp before training.
    Mark the run complete only after all four files have been saved.

    The files are written right after training, so the epoch results are kept even
    if a later step (such as the final test evaluation) fails. A retrained run
    loses its old summary row, because that row describes the old model.
    """
    completion_marker = completion_marker_path(
        experiment, variant_id, seed, output_dir=output_dir
    )

    if completion_marker.is_file():
        completion_marker.unlink()

    metadata = RunMetadata(
        experiment=experiment,
        variant_id=variant_id,
        variant=variant,
        seed=seed,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        device=device,
        git_commit_hash=get_git_commit_hash(),
        timestamp=datetime.now(UTC),
    )

    run = train_run(variant, variant_id, seed, epochs, device)
    remove_run_summary(
        variant_id, seed, summary_csv_path(experiment, output_dir=output_dir)
    )
    save_run_epochs(
        run.epochs, run_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    )
    save_run_batches(
        run.batches,
        batches_csv_path(experiment, variant_id, seed, output_dir=output_dir),
    )
    save_run_metadata(metadata, output_dir=output_dir)
    torch.save(
        run.model.state_dict(),
        model_path(experiment, variant_id, seed, output_dir=output_dir),
    )
    completion_marker.touch()

    return run


def is_run_finished(
    experiment: ExperimentType,
    variant_id: str,
    seed: int,
    expected_epochs: int,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> bool:
    """Return whether the run is complete for the requested number of epochs.

    Require a completion marker, epoch and batch CSVs, metadata JSON and model
    weights. Only the epoch CSV is read. It must contain exactly `expected_epochs`
    records.
    """
    completion_marker = completion_marker_path(
        experiment, variant_id, seed, output_dir=output_dir
    )
    path_csv = run_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    batch_csv = batches_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    model_file = model_path(experiment, variant_id, seed, output_dir=output_dir)
    metadata_file = metadata_path(experiment, variant_id, seed, output_dir=output_dir)

    if (
        not completion_marker.is_file()
        or not path_csv.is_file()
        or not batch_csv.is_file()
        or not model_file.is_file()
        or not metadata_file.is_file()
    ):
        return False

    epochs = load_run_epochs(path_csv)

    return len(epochs) == expected_epochs

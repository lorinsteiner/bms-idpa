import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from idpa.experiments.shared.dataset.loaders import create_training_loaders
from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    EpochResult,
    ExperimentType,
    run_csv_path,
    save_run_epochs,
)
from idpa.experiments.shared.output.results import model_path
from idpa.lib.ai.neuralnetwork.loss import loss_module
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.ai.neuralnetwork.optimization import build_optimizer
from idpa.lib.ai.neuralnetwork.variant import Variant


@dataclass(frozen=True)
class Metrics:
    """Mean loss and accuracy (fraction 0-1) of a model over one dataset."""

    loss: float
    accuracy: float


class MetricsTracker:
    """Accumulates loss and correct predictions over the batches of one pass."""

    def __init__(self) -> None:
        self.summed_loss = 0.0
        self.correct_predictions_count = 0
        self.image_count = 0

    def update(
        self, batch_loss: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Add one batch. The loss is weighted by the batch size, because the last
        batch of an epoch can be smaller than the others."""
        batch_size = len(labels)
        predictions = outputs.argmax(dim=1)

        self.summed_loss += batch_loss.item() * batch_size
        self.correct_predictions_count += predictions.eq(labels).sum().item()
        self.image_count += batch_size

    def result(self) -> Metrics:
        """Return the mean loss and accuracy over all batches added so far."""
        return Metrics(
            loss=self.summed_loss / self.image_count,
            accuracy=self.correct_predictions_count / self.image_count,
        )


@dataclass(frozen=True)
class TrainedRun:
    """The trained model of one run and the results of each of its epochs."""

    model: NeuralNetwork
    epochs: list[EpochResult]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Metrics:
    """Train `model` for one epoch over `loader` and update its weights.

    Loss and accuracy are running averages over the epoch: each batch is counted
    with the predictions made before that batch's weight update.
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


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    device: torch.device,
) -> Metrics:
    """Measure loss and accuracy of `model` on `loader` without changing its
    weights. Used for validation here and for the test set in the final evaluation.
    """
    model.eval()
    tracker = MetricsTracker()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs: torch.Tensor = model(images)
            batch_loss: torch.Tensor = loss_fn(outputs, labels)

            tracker.update(batch_loss, outputs, labels)

    return tracker.result()


def train_run(
    variant: Variant,
    variant_id: str,
    seed: int,
    epochs: int,
) -> TrainedRun:
    """Train one configuration with one seed for `epochs` epochs.

    After each epoch the model is evaluated on the validation set. `time_s` is the
    training time of the epoch only, without validation. The test set is not
    loaded at all. Nothing is saved here; use `train_and_save` for experiment runs.
    """
    loaders = create_training_loaders(seed)
    device = variant.device
    model = NeuralNetwork(variant, variant_id, seed).to(device)
    loss_fn = loss_module(variant.lossFunction)
    optimizer = build_optimizer(variant.optimization, model.parameters())

    results: list[EpochResult] = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_metrics = train_one_epoch(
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

        print(f"{variant_id} epoch {epoch}: {validation_metrics.accuracy:.3f}")

    return TrainedRun(model=model, epochs=results)


def train_and_save(
    variant: Variant,
    variant_id: str,
    seed: int,
    epochs: int,
    experiment: ExperimentType,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> TrainedRun:
    """Train one run with `train_run` and save its epoch results as one CSV.

    The CSV is written right after training, so the epoch results are kept even if
    a later step (such as the final test evaluation) fails.
    """
    run = train_run(variant, variant_id, seed, epochs)
    save_run_epochs(
        run.epochs, run_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    )
    torch.save(
        run.model.state_dict(),
        model_path(experiment, variant_id, seed, output_dir=output_dir),
    )

    return run

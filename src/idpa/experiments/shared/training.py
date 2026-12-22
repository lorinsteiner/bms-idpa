import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from idpa.experiments.shared.dataset.loaders import create_data_loaders
from idpa.experiments.shared.output import (
    DEFAULT_OUTPUT_DIR,
    EpochResult,
    ExperimentType,
    run_csv_path,
    save_run_epochs,
)
from idpa.lib.ai.neuralnetwork.loss import loss_module
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.ai.neuralnetwork.optimization import optimizer
from idpa.lib.ai.neuralnetwork.variant import Variant


@dataclass(frozen=True)
class Evaluation:
    """Mean loss and accuracy (fraction 0-1) of a model over one dataset."""

    loss: float
    accuracy: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    opt: torch.optim.Optimizer,
    device: torch.device,
) -> Evaluation:
    """Train `model` for one epoch over `loader` and update its weights.

    Loss and accuracy are running averages over the epoch: each batch is counted
    with the predictions made before that batch's weight update.
    """
    model.train()

    summed_loss = 0.0
    correct_predictions_count = 0
    image_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs: torch.Tensor = model(images)
        batch_loss: torch.Tensor = loss_fn(outputs, labels)

        predictions = outputs.argmax(dim=1)

        opt.zero_grad()
        batch_loss.backward()
        opt.step()

        summed_loss += batch_loss.item() * len(images)
        correct_predictions_count += predictions.eq(labels).sum().item()
        image_count += len(images)

    return Evaluation(
        loss=summed_loss / image_count,
        accuracy=correct_predictions_count / image_count,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    device: torch.device,
) -> Evaluation:
    """Measure loss and accuracy of `model` on `loader` without changing its
    weights. Used for validation here and for the test set in the final evaluation.
    """
    model.eval()

    summed_loss = 0.0
    correct_predictions_count = 0
    image_count = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs: torch.Tensor = model(images)
            batch_loss: torch.Tensor = loss_fn(outputs, labels)

            predictions = outputs.argmax(dim=1)

            summed_loss += batch_loss.item() * len(images)
            correct_predictions_count += predictions.eq(labels).sum().item()
            image_count += len(images)

    return Evaluation(
        loss=summed_loss / image_count,
        accuracy=correct_predictions_count / image_count,
    )


def train_run(
    variant: Variant,
    variant_id: str,
    seed: int,
    epochs: int,
    experiment: ExperimentType,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[EpochResult]:
    """Train one configuration with one seed for `epochs` epochs.

    After each epoch the model is evaluated on the validation set. `time_s` is the
    training time of the epoch only, without validation. The test set is never
    used. The epoch results are saved as one CSV under `output_dir` and returned.
    """
    loaders = create_data_loaders(seed)
    device = variant.device
    model = NeuralNetwork(variant, variant_id, seed).to(device)
    loss_fn = loss_module(variant.lossFunction)
    opt = optimizer(variant.optimization, model.parameters())

    results: list[EpochResult] = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_result = train_one_epoch(model, loaders.train, loss_fn, opt, device)
        end = time.perf_counter()

        time_s = end - start

        validation_result = evaluate(model, loaders.validation, loss_fn, device)

        result = EpochResult(
            variant=variant_id,
            seed=seed,
            epoch_index=epoch,
            train_loss=train_result.loss,
            train_accuracy=train_result.accuracy,
            validation_loss=validation_result.loss,
            validation_accuracy=validation_result.accuracy,
            time_s=time_s,
        )
        results.append(result)

        print(f"{variant_id} epoch {epoch}: {validation_result.accuracy:.3f}")

    path = run_csv_path(experiment, variant_id, seed, output_dir=output_dir)
    save_run_epochs(results, path)

    return results

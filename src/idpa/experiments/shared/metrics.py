"""Measure loss and accuracy of a model.

Training and the final evaluation both use this module. It does not know which
dataset it measures, so neither of them depends on the other.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class Metrics:
    """Mean loss and accuracy (fraction 0-1) of a model over a dataset or batch."""

    loss: float
    accuracy: float


class MetricsTracker:
    """Accumulates loss and correct predictions over the batches of one pass."""

    def __init__(self) -> None:
        self.summed_loss = 0.0
        self.correct_predictions_count = 0
        self.image_count = 0
        self.batch_metrics: list[Metrics] = []

    def update(
        self, batch_loss: torch.Tensor, outputs: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Add one batch and store its own metrics.

        The loss is weighted by the batch size, because the last batch of an epoch
        can be smaller than the others.
        """
        batch_size = len(labels)
        predictions = outputs.argmax(dim=1)

        loss = batch_loss.item()
        correct_predictions = int(predictions.eq(labels).sum().item())

        self.summed_loss += loss * batch_size
        self.correct_predictions_count += correct_predictions
        self.image_count += batch_size

        self.batch_metrics.append(
            Metrics(loss=loss, accuracy=correct_predictions / batch_size)
        )

    def result(self) -> tuple[Metrics, list[Metrics]]:
        """Return the mean metrics over all batches added so far, and the metrics of
        each single batch in the order they were added."""
        return Metrics(
            loss=self.summed_loss / self.image_count,
            accuracy=self.correct_predictions_count / self.image_count,
        ), self.batch_metrics


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    device: torch.device,
) -> Metrics:
    """Measure loss and accuracy of `model` on `loader` without changing its
    weights. Training uses it for the validation set after every epoch, and
    `evaluate_run` uses it once for the test set.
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

    metrics, _ = tracker.result()
    return metrics

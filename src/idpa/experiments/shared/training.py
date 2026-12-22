from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class Evaluation:
    loss: float
    accuracy: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Evaluation:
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

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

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

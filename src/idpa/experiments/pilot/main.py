import torch

from idpa.experiments.shared.random import enable_determinism


def run(device: torch.device) -> None:
    enable_determinism()
    print(f"Pilot experiment on {device}!")

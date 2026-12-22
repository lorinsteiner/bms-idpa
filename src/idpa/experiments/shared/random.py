import numpy as np
import torch

seeds = [
    6137782349153105191,
    8105000158124317790,
    13092188962221559300,
    762690118448033575,
    1815694167437614983,
]


def enable_determinism() -> None:
    """Enforce deterministic PyTorch algorithms for reproducible experiments."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

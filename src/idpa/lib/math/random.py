import numpy as np


class Random:
    """Only use this class outside of the neural network, when it is not possible to use the PyTorch random number generator."""

    def __init__(self, seed: int | None = None):
        self.generator = np.random.default_rng(seed)

    def rand_int(self, min: int = 0, max: int = 1):
        return self.generator.integers(min, max)

    def rand_float(self, min: float = 0.0, max: float = 1.0):
        return self.generator.uniform(min, max)


random = Random()

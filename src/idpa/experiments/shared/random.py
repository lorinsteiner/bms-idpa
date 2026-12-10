import numpy as np

seeds = [
    6137782349153105191,
    8105000158124317790,
    13092188962221559300,
    762690118448033575,
    1815694167437614983
]

def random_number_generators():
    """Only use for own implementation of neural network"""
    return [
        np.random.default_rng(seed) for seed in seeds
    ]

from idpa.lib.math.random import Random

seeds = [
    6137782349153105191,
    8105000158124317790,
    13092188962221559300,
    762690118448033575,
    1815694167437614983
]

def randoms():
    return [
        Random(seed=seed) for seed in seeds
    ]

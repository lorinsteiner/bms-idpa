import math
from enum import StrEnum

from torch import Generator, nn
from torch.nn.init import _NonlinearityType

from idpa.lib.ai.neuralnetwork.activations import Activation


class Initialization(StrEnum):
    HE = "He"
    XAVIER = "Xavier"
    NAIVE = "Naive"


def init_parameters(
    initialization: Initialization,
    activation: Activation,
    module: nn.Module,
    generator: Generator,
):
    if isinstance(module, nn.Linear):
        n_in = module.in_features
        n_out = module.out_features
        match initialization:
            case Initialization.HE:
                # U[-sqrt(6/n_in), +sqrt(6/n_in)] → Var = 2/n_in
                limit = math.sqrt(6 / n_in)
            case Initialization.XAVIER:
                # U[-sqrt(6/(n_in+n_out)), +sqrt(6/(n_in+n_out))] → Var = 2/(n_in+n_out)
                limit = math.sqrt(6 / (n_in + n_out))
            case Initialization.NAIVE:
                # U[-1/sqrt(n_in), +1/sqrt(n_in)] → Var = 1/(3·n_in)
                limit = 1 / math.sqrt(n_in)
        nn.init.normal_(module.weight, mean=0, std=limit, generator=generator)
        nn.init.zeros_(module.bias)


def _map(activation: Activation) -> _NonlinearityType:
    match activation:
        case Activation.RELU:
            return "relu"
        case Activation.SIGMOID:
            return "sigmoid"
        case Activation.TANH:
            return "tanh"

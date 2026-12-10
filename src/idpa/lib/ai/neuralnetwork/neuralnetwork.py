import torch
from idpa.lib.ai.neuralnetwork.initialization import init_parameters
from idpa.lib.ai.neuralnetwork.activations import activation_module
from torch import nn

from idpa.lib.ai.neuralnetwork.variant import Variant

class NeuralNetwork(nn.Module):

    def __init__(self, variant: Variant, id: str, seed: int):
        super().__init__()

        super().to(variant.device)

        self.variant = variant
        self.id = id
        self.seed = seed

        self.generator = torch.Generator().manual_seed(seed)

        # layer initialization
        self.layers = nn.Sequential()
        self.layers.append(nn.Flatten())

        allLayers = variant.allLayers()
        lastHiddenIndex = len(allLayers) - 1
        prevLayer: int | None = None

        for index, layer in enumerate(allLayers):
            if prevLayer is None:
                prevLayer = layer
                continue
            if index == lastHiddenIndex:
                continue

            self.layers.append(nn.Linear(prevLayer, layer))
            if index != lastHiddenIndex - 1:
                self.layers.append(activation_module(variant.activation))

            prevLayer = layer

        # nn.CrossEntropyLoss internally applies softmax, so no additional nn.Softmax is necessary

        # parameter initialization
        self.apply(lambda module : init_parameters(variant.initialization, variant.activation, module, self.generator))

    def forward(self, x):
        return self.layers(x)
    



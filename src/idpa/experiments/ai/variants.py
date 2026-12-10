from idpa.experiments.shared.settings import DEVICE
from dataclasses import replace

from idpa.lib.ai.neuralnetwork.activations import Activation
from idpa.lib.ai.neuralnetwork.initialization import Initialization
from idpa.lib.ai.neuralnetwork.loss import Loss
from idpa.lib.ai.neuralnetwork.optimization import Optimization, OptimizationType
from idpa.lib.ai.neuralnetwork.variant import Variant

SGD_LEARNING_RATE = 0.01  # TODO: set after pilot experiment
SGD_MOMENTUM = 0.9

# K0: baseline model
baseline = Variant(
    inputLayer=28 * 28,
    hiddenLayers=[128] * 2,
    outputLayer=10,
    activation=Activation.RELU,
    initialization=Initialization.HE,
    optimization=Optimization(OptimizationType.ADAM, 0.001),
    lossFunction=Loss.CROSS_ENTROPY,
    device=DEVICE,
)

# K1 to K11: variants
variants: list[Variant] = [
    baseline,                                                                                                      # K0
    replace(baseline, activation=Activation.RELU, initialization=Initialization.XAVIER),                           # K1
    replace(baseline, activation=Activation.SIGMOID, initialization=Initialization.HE),                            # K2
    replace(baseline, activation=Activation.SIGMOID, initialization=Initialization.XAVIER),                        # K3
    replace(baseline, activation=Activation.TANH, initialization=Initialization.HE),                               # K4
    replace(baseline, activation=Activation.TANH, initialization=Initialization.XAVIER),                           # K5
    replace(baseline, hiddenLayers=[128]),                                                                         # K6: 1 hidden layer
    replace(baseline, hiddenLayers=[128] * 4),                                                                     # K7: 4 hidden layers
    replace(baseline, hiddenLayers=[32] * 2),                                                                      # K8: width 32
    replace(baseline, hiddenLayers=[512] * 2),                                                                     # K9: width 512
    replace(baseline, optimization=Optimization(OptimizationType.SGD, SGD_LEARNING_RATE)),                         # K10
    replace(baseline, optimization=Optimization(OptimizationType.SGD, SGD_LEARNING_RATE, momentum=SGD_MOMENTUM)),  # K11
]

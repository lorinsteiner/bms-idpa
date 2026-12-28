import subprocess
import sys

import pytest
from torch import optim, nn
from torch.nn import Linear

from idpa.experiments.shared import settings
from idpa.experiments.shared.settings import DeviceType, init_settings
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork
from idpa.lib.ai.neuralnetwork.optimization import build_optimizer

if not hasattr(settings, "DEVICE"):
    init_settings(DeviceType.CPU)

from idpa.experiments.shared.variants import variants
from idpa.lib.ai.neuralnetwork.neuralnetwork import NeuralNetwork


def _count_parameters(nn: NeuralNetwork) -> int:
    return sum(param.numel() for param in nn.parameters())


@pytest.mark.parametrize(
    ("variant_index", "variant_id", "expected_params"),
    [
        pytest.param(0, "K0", 118_282, id="K0-baseline"),
        pytest.param(1, "K1", 118_282, id="K1-relu-xavier"),
        pytest.param(2, "K2", 118_282, id="K2-sigmoid-he"),
        pytest.param(3, "K3", 118_282, id="K3-sigmoid-xavier"),
        pytest.param(4, "K4", 118_282, id="K4-tanh-he"),
        pytest.param(5, "K5", 118_282, id="K5-tanh-xavier"),
        pytest.param(6, "K6", 101_770, id="K6-1-layer"),
        pytest.param(7, "K7", 151_306, id="K7-4-layers"),
        pytest.param(8, "K8", 26_506, id="K8-width-32"),
        pytest.param(9, "K9", 669_706, id="K9-width-512"),
        pytest.param(10, "K10", 118_282, id="K10-sgd"),
        pytest.param(11, "K11", 118_282, id="K11-sgd-momentum"),
    ],
)
def test_parameter_counts_match_documentation(
    variant_index: int,
    variant_id: str,
    expected_params: int,
) -> None:
    model = NeuralNetwork(variants[variant_index], id=variant_id, seed=42)

    assert _count_parameters(model) == expected_params


@pytest.mark.parametrize(
    ("variant_index", "expected_variance"),
    [
        pytest.param(0, 2 / 784, id="K0-relu-he"),
        pytest.param(1, 2 / (784 + 128), id="K1-relu-xavier"),
        pytest.param(2, 2 / 784, id="K2-sigmoid-he"),
        pytest.param(3, 2 / (784 + 128), id="K3-sigmoid-xavier"),
        pytest.param(4, 2 / 784, id="K4-tanh-he"),
        pytest.param(5, 2 / (784 + 128), id="K5-tanh-xavier"),
    ],
)
def test_weight_initialization_variance(
    variant_index: int, expected_variance: float
) -> None:
    model = NeuralNetwork(variants[variant_index], id=f"K{variant_index}", seed=42)
    # First layer has 784 in and 128 out
    layer = next(module for module in model.layers if isinstance(module, nn.Linear))
    actual_variance = layer.weight.detach().var().item()

    assert actual_variance == pytest.approx(expected_variance, rel=0.05)


@pytest.mark.parametrize(
    ("variant_index", "expected_optimizer_type"),
    [
        pytest.param(0, optim.Adam, id="K0-baseline"),
        pytest.param(1, optim.Adam, id="K1-relu-xavier"),
        pytest.param(2, optim.Adam, id="K2-sigmoid-he"),
        pytest.param(3, optim.Adam, id="K3-sigmoid-xavier"),
        pytest.param(4, optim.Adam, id="K4-tanh-he"),
        pytest.param(5, optim.Adam, id="K5-tanh-xavier"),
        pytest.param(6, optim.Adam, id="K6-1-layer"),
        pytest.param(7, optim.Adam, id="K7-4-layers"),
        pytest.param(8, optim.Adam, id="K8-width-32"),
        pytest.param(9, optim.Adam, id="K9-width-512"),
        pytest.param(10, optim.SGD, id="K10-sgd"),
        pytest.param(11, optim.SGD, id="K11-sgd-momentum"),
    ],
)
def test_optimizer_type(
    variant_index: int,
    expected_optimizer_type: type[optim.Optimizer],
) -> None:
    nn = NeuralNetwork(variants[variant_index], id=f"K{variant_index}", seed=42)
    opt = build_optimizer(variants[variant_index].optimization, nn.parameters())

    assert isinstance(opt, expected_optimizer_type)


@pytest.mark.parametrize(
    ("variant_index", "expected_learning_rate"),
    [
        pytest.param(0, 0.001, id="K0-baseline"),
        pytest.param(1, 0.001, id="K1-relu-xavier"),
        pytest.param(2, 0.001, id="K2-sigmoid-he"),
        pytest.param(3, 0.001, id="K3-sigmoid-xavier"),
        pytest.param(4, 0.001, id="K4-tanh-he"),
        pytest.param(5, 0.001, id="K5-tanh-xavier"),
        pytest.param(6, 0.001, id="K6-1-layer"),
        pytest.param(7, 0.001, id="K7-4-layers"),
        pytest.param(8, 0.001, id="K8-width-32"),
        pytest.param(9, 0.001, id="K9-width-512"),
        pytest.param(10, 0.01, id="K10-sgd"),
        pytest.param(11, 0.001, id="K11-sgd-momentum"),
    ],
)
def test_learning_rate(
    variant_index: int,
    expected_learning_rate: float,
) -> None:
    nn = NeuralNetwork(variants[variant_index], id=f"K{variant_index}", seed=42)
    opt = build_optimizer(variants[variant_index].optimization, nn.parameters())

    assert opt.param_groups[0]["lr"] == expected_learning_rate


@pytest.mark.parametrize(
    ("variant_index", "expected_momentum"),
    [pytest.param(10, 0.0, id="K10-sgd"), pytest.param(11, 0.9, id="K11-sgd-momentum")],
)
def test_optimizer_momentum(
    variant_index: int,
    expected_momentum: float,
) -> None:
    nn = NeuralNetwork(variants[variant_index], id=f"K{variant_index}", seed=42)
    opt = build_optimizer(variants[variant_index].optimization, nn.parameters())

    assert opt.param_groups[0]["momentum"] == expected_momentum


@pytest.mark.parametrize(
    ("variant_index", "expected_activation", "expected_initialization"),
    [
        pytest.param(0, nn.ReLU, "He", id="K0-baseline"),
        pytest.param(1, nn.ReLU, "Xavier", id="K1-relu-xavier"),
        pytest.param(2, nn.Sigmoid, "He", id="K2-sigmoid-he"),
        pytest.param(3, nn.Sigmoid, "Xavier", id="K3-sigmoid-xavier"),
        pytest.param(4, nn.Tanh, "He", id="K4-tanh-he"),
        pytest.param(5, nn.Tanh, "Xavier", id="K5-tanh-xavier"),
    ],
)
def test_neuralnetwork_properties(
    variant_index: int,
    expected_activation: type[nn.Module],
    expected_initialization: str,
) -> None:
    model = NeuralNetwork(variants[variant_index], id=f"K{variant_index}", seed=42)

    assert model.variant.initialization.value == expected_initialization

    assert [type(layer) for layer in model.layers] == [
        nn.Flatten,
        nn.Linear,
        expected_activation,
        nn.Linear,
        expected_activation,
        nn.Linear,
    ]


def test_variants_can_be_imported_in_fresh_process() -> None:
    """Importing `variants` works without initializing global settings first."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from idpa.experiments.shared.variants import variants; assert len(variants) == 12",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

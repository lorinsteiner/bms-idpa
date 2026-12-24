import subprocess
import sys

import pytest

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
    nn = NeuralNetwork(variants[variant_index], id=variant_id, seed=42)

    assert _count_parameters(nn) == expected_params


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

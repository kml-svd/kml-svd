"""The PyTorch fallback for fast_hadamard_transform, vendored in LSVD's utils/_fht.py."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_fht():
    path = ROOT / "third_party/LSVD/fake_quant/utils/_fht.py"
    spec = importlib.util.spec_from_file_location("lsvd_fht", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sylvester(n):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


@pytest.mark.parametrize("n", [1, 2, 8, 64, 128])
def test_fallback_equals_sylvester_hadamard(n):
    fht = load_fht()
    torch.manual_seed(0)
    x = torch.randn(3, 5, n, dtype=torch.float64)
    got = fht._torch_hadamard_transform(x, 0.5)
    want = 0.5 * x @ sylvester(n).T
    assert torch.allclose(got, want)


def test_fallback_rejects_non_power_of_two():
    fht = load_fht()
    with pytest.raises(ValueError):
        fht._torch_hadamard_transform(torch.zeros(2, 12), 1.0)

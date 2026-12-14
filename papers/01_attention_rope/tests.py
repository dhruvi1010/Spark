"""Unit tests for 01: Attention + RoPE."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_forward_and_causality():
    torch.manual_seed(0)
    m = mod.Model(d_model=32, n_heads=4, n_layers=2)
    x = torch.randn(2, 10, 32)
    out = assert_shape_contract(m, x, (2, 10, 32))
    out.sum().backward()
    audit_gradients(m)

    # Causality check: changing token t=9 must not affect output at t=0
    x2 = x.clone()
    x2[:, 9, :] += 5.0
    with torch.no_grad():
        y1 = m(x)
        y2 = m(x2)
    assert torch.allclose(y1[:, :9, :], y2[:, :9, :], atol=1e-5)

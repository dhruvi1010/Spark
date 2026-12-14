"""Unit tests for 04: DDPM."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_ddpm_denoiser():
    m = mod.Model(data_dim=8, hidden_dim=32)
    x_t = torch.randn(4, 8)
    t = torch.randint(0, 100, (4,))
    out = assert_shape_contract(m, (x_t, t), (4, 8))
    out.sum().backward()
    audit_gradients(m)

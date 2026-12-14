"""Unit tests for 05: DDIM + CFG."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_ddim_cfg():
    m = mod.Model(data_dim=8, cond_dim=4, hidden_dim=32)
    x_t = torch.randn(3, 8)
    t = torch.tensor([10, 50, 90])
    cond = torch.randn(3, 4)
    out = assert_shape_contract(m, (x_t, t, cond), (3, 8))
    out.sum().backward()
    audit_gradients(m)

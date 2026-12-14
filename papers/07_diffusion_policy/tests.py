"""Unit tests for 07: Diffusion Policy."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_diffusion_policy():
    m = mod.Model(action_dim=2, obs_dim=5, pred_horizon=8, d_model=32)
    acts = torch.randn(2, 8, 2)
    t = torch.rand(2)
    obs = torch.randn(2, 3, 5)
    out = assert_shape_contract(m, (acts, t, obs), (2, 8, 2))
    out.sum().backward()
    audit_gradients(m)

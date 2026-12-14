"""Unit tests for NN. Set MODEL_IMPL=solution to verify the reference solution."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_forward_shape():
    m = mod.Model(d_model=16)
    x = torch.randn(2, 8, 16)
    assert_shape_contract(m, x, (2, 8, 16))

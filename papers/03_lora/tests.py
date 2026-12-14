"""Unit tests for 03: LoRA."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_lora_frozen_base():
    m = mod.Model(d_model=16, rank=4)
    x = torch.randn(2, 5, 16)
    out = assert_shape_contract(m, x, (2, 5, 16))
    out.sum().backward()
    audit_gradients(m, expected_frozen_names=["base"])

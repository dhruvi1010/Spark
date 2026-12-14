"""Unit tests for 02: ViT."""
from pathlib import Path
import torch

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module

mod = load_paper_module(Path(__file__).resolve().parent)


def test_vit_patch_tokens():
    m = mod.Model(img_size=32, patch_size=8, in_chans=3, d_model=32, n_heads=4, n_layers=2)
    x = torch.randn(2, 3, 32, 32)
    out = assert_shape_contract(m, x, (2, 16, 32))
    out.sum().backward()
    audit_gradients(m)

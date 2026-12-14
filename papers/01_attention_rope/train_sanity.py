"""Sanity gate for 01: Attention + RoPE."""
from pathlib import Path
import torch
import torch.nn.functional as F

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module, overfit_single_batch

mod = load_paper_module(Path(__file__).resolve().parent)


def run():
    torch.manual_seed(0)
    m = mod.Model(d_model=32, n_heads=4, n_layers=2)
    x = torch.randn(4, 12, 32)
    y = torch.randn(4, 12, 32)
    out = assert_shape_contract(m, x, (4, 12, 32))
    F.mse_loss(out, y).backward()
    audit_gradients(m)

    # Overfit target comes from a second random model, so it is reachable
    # (a random tensor is not: the final LayerNorm fixes each token's mean and variance).
    teacher = mod.Model(d_model=32, n_heads=4, n_layers=2).eval()
    with torch.no_grad():
        y_reach = teacher(x)
    m2 = mod.Model(d_model=32, n_heads=4, n_layers=2)
    overfit_single_batch(m2, (x, y_reach), lambda net, b: F.mse_loss(net(b[0]), b[1]), steps=400, lr=5e-3)
    print("[PASS] 01_attention_rope")


if __name__ == "__main__":
    run()

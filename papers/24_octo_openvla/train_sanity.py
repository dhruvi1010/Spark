"""Steps 2, 4, 5 of the pipeline: shape contract, gradient audit, single-batch overfit."""
from pathlib import Path
import torch
import torch.nn.functional as F

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module, overfit_single_batch

mod = load_paper_module(Path(__file__).resolve().parent)


def run():
    torch.manual_seed(0)
    model = mod.Model(d_model=16)
    x = torch.randn(4, 8, 16)
    target = torch.randn(4, 8, 16)
    out = assert_shape_contract(model, x, (4, 8, 16))
    F.mse_loss(out, target).backward()
    audit_gradients(model)

    model2 = mod.Model(d_model=16)
    overfit_single_batch(model2, (x, target), lambda m, b: F.mse_loss(m(b[0]), b[1]), steps=200, lr=1e-2)
    print("[PASS] train_sanity")


if __name__ == "__main__":
    run()

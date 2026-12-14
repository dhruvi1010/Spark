"""Steps 2, 4, 5 of the pipeline: shape contract, gradient audit, single-batch overfit.

LoRA can only learn a low-rank change of a frozen base, so the overfit target is made by
the same frozen base plus a different random low-rank update (reachable by construction).
"""
import copy
from pathlib import Path
import torch
import torch.nn.functional as F

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module, overfit_single_batch

mod = load_paper_module(Path(__file__).resolve().parent)


def run():
    torch.manual_seed(0)
    model = mod.Model(d_model=16, rank=4)
    x = torch.randn(4, 8, 16)
    out = assert_shape_contract(model, x, (4, 8, 16))
    out.sum().backward()
    audit_gradients(model, expected_frozen_names=["base"])

    student = mod.Model(d_model=16, rank=4)
    teacher = copy.deepcopy(student)
    with torch.no_grad():
        for name, p in teacher.named_parameters():
            if "lora" in name:
                p.copy_(torch.randn_like(p) * 0.3)
        target = teacher(x)
    overfit_single_batch(student, (x, target), lambda m, b: F.mse_loss(m(b[0]), b[1]), steps=1000, lr=1e-2)
    print("[PASS] 03_lora")


if __name__ == "__main__":
    run()

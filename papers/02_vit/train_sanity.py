"""Steps 2, 4, 5 of the pipeline: shape contract, gradient audit, single-batch overfit."""
from pathlib import Path
import torch
import torch.nn.functional as F

from sanity.checks import assert_shape_contract, audit_gradients, load_paper_module, overfit_single_batch

mod = load_paper_module(Path(__file__).resolve().parent)


def run():
    torch.manual_seed(0)
    cfg = dict(img_size=32, patch_size=8, in_chans=3, d_model=32, n_heads=4, n_layers=2)
    model = mod.Model(**cfg)
    x = torch.randn(4, 3, 32, 32)
    target = torch.randn(4, 16, 32)  # (B, N_patches, D)
    out = assert_shape_contract(model, x, (4, 16, 32))
    F.mse_loss(out, target).backward()
    audit_gradients(model)

    # Reachable target from a second random ViT (final LayerNorm makes random targets unreachable).
    teacher = mod.Model(**cfg).eval()
    with torch.no_grad():
        target_reach = teacher(x)
    model2 = mod.Model(**cfg)
    overfit_single_batch(model2, (x, target_reach), lambda m, b: F.mse_loss(m(b[0]), b[1]), steps=600, lr=3e-3)
    print("[PASS] 02_vit")


if __name__ == "__main__":
    run()

import torch
import torch.nn as nn
import torch.nn.functional as F

from sanity.checks import assert_shape_contract, audit_gradients, overfit_single_batch


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(4, 4)
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = torch.relu(self.frozen(x))
        return self.head(h)


def test_shape_contract_and_grad_audit():
    net = _TinyNet()
    x = torch.randn(3, 4)
    out = assert_shape_contract(net, x, (3, 2))
    out.sum().backward()
    audit_gradients(net, expected_frozen_names=["frozen"])


def test_overfit_single_batch():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
    batch = (torch.randn(8, 4), torch.randn(8, 2))

    def loss_fn(m, b):
        xb, yb = b
        return F.mse_loss(m(xb), yb)

    hist = overfit_single_batch(net, batch, loss_fn, steps=250, lr=1e-2, target_loss=1e-2)
    assert hist[-1] <= 1e-2

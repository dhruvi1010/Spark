"""06: Conditional Flow Matching (OT path).

Tensor shape contract:
    x_t: (B, D), t: (B,) -> v_pred: (B, D)
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        # TODO: velocity field network v_theta(x_t, t)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

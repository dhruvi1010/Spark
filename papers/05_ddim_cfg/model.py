"""05: DDIM + Classifier-Free Guidance.

Tensor shape contract:
    x_t: (B, D), t: (B,), cond: (B, C) -> (B, D)
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, cond_dim: int = 4, hidden_dim: int = 64):
        super().__init__()
        # TODO: conditional noise predictor supporting null-cond drop

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

"""NN: <Paper Title>

Tensor shape contract:
    input  : (B, ...)
    output : (B, ...)
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        # TODO: initialize submodules

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: implement forward pass
        raise NotImplementedError

"""Reference solution for NN: <Paper Title>."""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

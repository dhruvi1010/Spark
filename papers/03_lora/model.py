"""03: LoRA (Low-Rank Adaptation).

Tensor shape contract:
    input  : (B, T, d_in)
    output : (B, T, d_out)
"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        # TODO: frozen base nn.Linear + trainable A, B low-rank matrices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: base(x) + scaling * (x @ A^T @ B^T)
        raise NotImplementedError


class Model(nn.Module):
    def __init__(self, d_model: int = 32, rank: int = 4):
        super().__init__()
        # TODO: stack two LoRALinear layers with GELU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

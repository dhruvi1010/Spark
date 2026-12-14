"""01: Causal Transformer Block with RoPE.

Tensor shape contract:
    input  : (B, T, D)
    output : (B, T, D)
"""
import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0):
        super().__init__()
        # TODO: precompute cos/sin buffers for RoPE

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        # TODO: rotate q, k of shape (B, H, T, head_dim)
        raise NotImplementedError


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 512):
        super().__init__()
        # TODO: qkv proj, out proj, rope, causal mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (B, T, D) -> (B, T, D)
        raise NotImplementedError


class Model(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_seq_len: int = 512):
        super().__init__()
        # TODO: stack Pre-LN Transformer blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (B, T, D) -> (B, T, D)
        raise NotImplementedError

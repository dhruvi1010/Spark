"""07: Transformer Diffusion Policy over action chunks.

Tensor shape contract:
    noisy_actions: (B, T_p, A_dim), t: (B,), obs: (B, T_o, O_dim) -> (B, T_p, A_dim)
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, action_dim: int = 2, obs_dim: int = 5, pred_horizon: int = 8, d_model: int = 64):
        super().__init__()
        # TODO: obs encoder, action embed, TransformerDecoder cross-attending to obs

    def forward(self, noisy_actions: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

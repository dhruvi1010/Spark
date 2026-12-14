"""04: DDPM noise predictor and schedule.

Tensor shape contract:
    x_t : (B, D), t : (B,) -> eps_pred : (B, D)
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        # TODO: time embedding + MLP denoiser

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # TODO: predict noise eps of shape (B, data_dim)
        raise NotImplementedError

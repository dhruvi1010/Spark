"""Reference solution for 05: DDIM + CFG."""
import torch
import torch.nn as nn


def cfg_combine(eps_uncond: torch.Tensor, eps_cond: torch.Tensor, guidance_scale: float = 2.0) -> torch.Tensor:
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


def ddim_step(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    alpha_bar_t: torch.Tensor,
    alpha_bar_prev: torch.Tensor,
) -> torch.Tensor:
    x0_hat = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)
    return torch.sqrt(alpha_bar_prev) * x0_hat + torch.sqrt(1.0 - alpha_bar_prev) * eps_hat


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, cond_dim: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim + cond_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_norm = (t.float() / 100.0).unsqueeze(-1)
        return self.net(torch.cat([x_t, cond, t_norm], dim=-1))

"""Reference solution for 04: DDPM."""
import math
import torch
import torch.nn as nn


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DDPMScheduler:
    def __init__(self, num_steps: int = 100, beta_start: float = 1e-4, beta_end: float = 2e-2):
        self.num_steps = num_steps
        self.betas = torch.linspace(beta_start, beta_end, num_steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bars.to(x_0.device)[t].unsqueeze(-1)
        return torch.sqrt(ab) * x_0 + torch.sqrt(1.0 - ab) * noise


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(data_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        return self.net(torch.cat([x_t, te], dim=-1))

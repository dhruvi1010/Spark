"""Reference solution for 06: Flow Matching."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cfm_loss(model: nn.Module, x_1: torch.Tensor) -> torch.Tensor:
    b = x_1.shape[0]
    x_0 = torch.randn_like(x_1)
    t = torch.rand(b, device=x_1.device)
    t_col = t.unsqueeze(-1)
    x_t = (1.0 - t_col) * x_0 + t_col * x_1
    target_v = x_1 - x_0
    return F.mse_loss(model(x_t, t), target_v)


@torch.no_grad()
def euler_sample(model: nn.Module, shape: tuple, steps: int = 10, device: str = "cpu") -> torch.Tensor:
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((shape[0],), i * dt, device=device)
        x = x + dt * model(x, t)
    return x


class Model(nn.Module):
    def __init__(self, data_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, t.unsqueeze(-1)], dim=-1))

"""Reference solution for 03: LoRA."""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = nn.Linear(d_in, d_out)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return self.base(x) + delta


class Model(nn.Module):
    def __init__(self, d_model: int = 32, rank: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            LoRALinear(d_model, d_model, rank=rank),
            nn.GELU(),
            LoRALinear(d_model, d_model, rank=rank),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

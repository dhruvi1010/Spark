"""Reference solution for 07: Transformer Diffusion Policy."""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, action_dim: int = 2, obs_dim: int = 5, pred_horizon: int = 8, d_model: int = 64):
        super().__init__()
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.act_proj = nn.Linear(action_dim, d_model)
        self.time_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, pred_horizon, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=4 * d_model, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.head = nn.Linear(d_model, action_dim)

    def forward(self, noisy_actions: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        memory = self.obs_proj(obs)  # (B, T_o, D)
        t_tok = self.time_proj(t.float().unsqueeze(-1)).unsqueeze(1)  # (B, 1, D)
        memory = torch.cat([t_tok, memory], dim=1)
        tgt = self.act_proj(noisy_actions) + self.pos_emb[:, : noisy_actions.shape[1], :]
        h = self.decoder(tgt, memory)
        return self.head(h)

"""Step 2: causal transformer (paper 01) predicts the next state from the history of (state, action).

Input tokens : (B, T, D) after a linear embed of concat[state, action]
Target       : states shifted by one step
"""
import numpy as np
import torch
import torch.nn as nn

from _common import PAPERS, OUT
from sanity.checks import load_paper_module

attn = load_paper_module(PAPERS / "01_attention_rope")


class DynamicsModel(nn.Module):
    def __init__(self, s_dim: int = 2, a_dim: int = 1, d_model: int = 64):
        super().__init__()
        # TODO: embed (s_dim + a_dim) -> d_model, attn.Model(d_model=...), head d_model -> s_dim

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # TODO: (B, T, s_dim), (B, T, a_dim) -> (B, T, s_dim)
        raise NotImplementedError


def main(epochs: int = 200):
    d = np.load(OUT / "rollouts.npz")
    # TODO: train, compare to copy-last-state baseline, save loss plot to OUT / "dynamics_loss.png"
    raise NotImplementedError


if __name__ == "__main__":
    main()

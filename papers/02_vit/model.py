"""02: Vision Transformer (ViT) returning spatial patch tokens.

Tensor shape contract:
    input  : (B, C, H, W)
    output : (B, N, D) where N = (H // patch_size) * (W // patch_size)
"""
import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, in_chans: int = 3, patch_size: int = 8, d_model: int = 64):
        super().__init__()
        # TODO: Conv2d patch projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (B, C, H, W) -> (B, N, D)
        raise NotImplementedError


class Model(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 8, in_chans: int = 3, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        # TODO: patch_embed, pos_embed, encoder blocks, norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (B, C, H, W) -> (B, N, D)
        raise NotImplementedError

"""Step 3: render pendulum frames with mujoco.Renderer and push them through the ViT (paper 02)."""
import numpy as np
import torch

from _common import PAPER, SCENES, OUT
from sanity.checks import load_paper_module

vit = load_paper_module(PAPER)


def render_frames(n: int = 16, size: int = 32) -> np.ndarray:
    # TODO: load SCENES / "pendulum.xml", step with random torques, render camera "side" at (size, size),
    #       return uint8 array (n, size, size, 3)
    raise NotImplementedError


def main():
    # TODO: frames -> float tensor (B, 3, H, W) in [0, 1] -> vit.Model(img_size=32, ...) -> check shape,
    #       save a PCA plot of embeddings vs pendulum angle to OUT / "vit_embed.png"
    raise NotImplementedError


if __name__ == "__main__":
    main()

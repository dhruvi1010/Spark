# Paper 19: 3D Gaussian Splatting for Real-Time Radiance Field Rendering

**Authors**: Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuehler, George Drettakis (SIGGRAPH 2023)
**Paper**: [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)
**Stage**: 7 | **Prereqs**: `02` | **Implement**: 2D splat rasteriser with alpha compositing and a differentiable optimisation loop

---

## 1. The Historical Breaking Point (What Broke Before This?)

NeRF gives beautiful novel views but is implicit: every pixel requires dozens of MLP queries along a ray, so both training and rendering are slow. Faster variants (hash grids, TensoRF) still struggle with real-time, high-resolution rendering.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Represent the scene with **many explicit, translucent blobs** (3D Gaussians). Projecting a Gaussian onto the image gives a 2D Gaussian (a splat). Sort splats by depth and alpha-composite them: no ray marching, so rendering is fast and fully differentiable. Start from a sparse point cloud (from structure-from-motion) and let optimisation move, resize, recolour, split and prune blobs.

---

## 3. Mathematical Derivation (Step-by-Step)

Each Gaussian has mean $\mu\in\mathbb R^3$, covariance $\Sigma = R S S^\top R^\top$ (rotation quaternion and scale vector keep $\Sigma$ positive semidefinite), opacity $\alpha$, and view-dependent colour via spherical harmonics.

**Projection**: with viewing transform $W$ and Jacobian $J$ of the local affine approximation of the projective map,
$$\Sigma' = J W \Sigma W^\top J^\top\ (\text{take the } 2\times2 \text{ block})$$
**Pixel colour** by front-to-back compositing of depth-sorted splats:
$$C = \sum_{i=1}^{N} c_i\,\alpha_i\prod_{j<i}(1-\alpha_j),\qquad \alpha_i = o_i\exp\Big(-\tfrac12 (x-\mu'_i)^\top\Sigma_i'^{-1}(x-\mu'_i)\Big)$$
**Loss**: $(1-\lambda)\,\mathcal L_1 + \lambda\,\mathcal L_{\text{D-SSIM}}$ with $\lambda=0.2$.
**Adaptive density control**: clone small Gaussians with large positional gradient (under-reconstruction), split large ones, prune low-opacity ones, and periodically reset opacity.
A tile-based GPU rasteriser sorts per 16x16 tile for speed.

---

## 4. Tensor Contracts

```
means (N, 3)  quats (N, 4)  scales (N, 3)  opacity (N,)  sh_coeffs (N, K, 3)
camera: viewmat (4, 4), K (3, 3)
rendered image: (H, W, 3)       loss vs target: scalar
```

---

## 5. What You Implement Here

A **2D toy**: fit a set of 2D Gaussians to an image with the same alpha compositing formula, differentiable in PyTorch, then extend to a simple 3D to 2D projection with a pinhole camera. Skip the CUDA tile rasteriser and spherical harmonics beyond degree 0. For real scenes use `gsplat` or the original code on the 4090.

---

## 6. Robot Connection

Phone scans become high-quality, editable scene representations for digital twins (`20`) and for rendering synthetic training views of real scenes.

---

## 7. Downstream Unlocks

`20` RialTo (Real2Sim2Real), extra `E04` F3RM (feature fields), scene capture in the Real2Sim lab.

---

## 8. Self-Check Questions

1. Why parameterise covariance with a rotation and a scale and not directly?
2. Write the alpha compositing formula and explain why depth sorting matters.
3. How does clone vs split address under- and over-reconstruction?
4. Why is rendering fast compared with NeRF?
5. What does a Gaussian scene lack for simulation (physics, contact geometry), and how is it patched?

---

## Further Reading
- Kerbl et al. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering*.
- Mildenhall et al. (2020). *NeRF*.
- Ye et al. (2024). *gsplat: An Open-Source Library for Gaussian Splatting*.

# Paper 04: Denoising Diffusion Probabilistic Models (DDPM)

**Authors**: Jonathan Ho, Ajay Jain, Pieter Abbeel (NeurIPS 2020)
**Paper**: [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
**Stage**: 2 | **Prereqs**: `01` | **Implement**: `SinusoidalTimeEmb`, `DDPMScheduler.q_sample`, `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Generative models faced a trilemma: GANs are sharp and fast but unstable and mode-dropping; VAEs and flows train stably but give blurry or constrained samples; autoregressive models are accurate but sample one token at a time. Diffusion had been proposed (Sohl-Dickstein 2015) but never matched GAN quality.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Destroying structure is easy: keep adding a little Gaussian noise until the data is pure noise. That forward process needs no learning. Now ask the network to undo **one tiny step** of noise. A tiny step is nearly Gaussian, so the reverse step is a simple regression problem. Chain $T$ of them and you can generate from noise.

---

## 3. Mathematical Derivation (Step-by-Step)

### 3.1 Forward process
$$q(x_t\mid x_{t-1}) = \mathcal N\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big)$$
With $\alpha_t = 1-\beta_t$ and $\bar\alpha_t=\prod_{s\le t}\alpha_s$, sums of Gaussians give a **closed form**:
$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I)$$
You can jump to any $t$ in one operation. This is `q_sample`.

### 3.2 Reverse step
The true posterior $q(x_{t-1}\mid x_t, x_0)$ is Gaussian with mean
$$\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t$$
Substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$:
$$\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big)$$
So the network only has to **predict the noise**.

### 3.3 Loss
$$L_{\text{simple}} = \mathbb E_{t,x_0,\epsilon}\big\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\ t)\big\|^2$$

### 3.4 Sampling
$x_T\sim\mathcal N(0,I)$; for $t=T..1$: $x_{t-1} = \mu_\theta(x_t,t) + \sigma_t z$, $z\sim\mathcal N(0,I)$ ($z=0$ at the last step).

### 3.5 Time conditioning
The network must know the noise level. Timestep $t$ is turned into a sinusoidal embedding (same idea as Transformer positions) and fed into every block.

---

## 4. Tensor Contracts

```
x_0: (B, D)  (or (B, C, H, W) for images)
t:   (B,) ints in [0, T-1]
eps ~ N(0, I): same shape as x_0
x_t = q_sample(x_0, t, eps): same shape as x_0
t_emb = SinusoidalTimeEmb(t): (B, H_emb)
eps_hat = Model(x_t, t): same shape as x_0
loss = mse(eps_hat, eps)
```

---

## 5. What You Implement Here

- `SinusoidalTimeEmb`: `(B,) -> (B, dim)`.
- `DDPMScheduler`: `betas`, `alphas`, `alpha_bars`, and `q_sample`.
- `Model`: small MLP noise predictor on vector data (`data_dim` default 8), the same interface robot action vectors use later.

Image U-Nets are skipped here; the DL-33 repo's `core/ddpm.py` is a good reference when you want images.

---

## 6. Robot Connection

Treat a robot **action chunk** as the data $x_0$ and condition on observations. That is Diffusion Policy (`07`). Same loss, same sampler.

---

## 7. Downstream Unlocks

`05` DDIM + CFG (faster, guided sampling), `06` Flow Matching (straight paths), `07` Diffusion Policy.

---

## 8. Self-Check Questions

1. Derive $q(x_t\mid x_0)$ from the one-step kernel.
2. Why is predicting $\epsilon$ equivalent to predicting $x_0$ or $\mu$? Write the conversion.
3. Why must the network be told $t$?
4. What goes wrong at high noise if the schedule decays $\bar\alpha_T$ too slowly?
5. Why does sampling need about 1000 steps here, and what in `05` fixes that?

---

## Further Reading
- Ho, Jain, Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
- Sohl-Dickstein et al. (2015). *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*.
- Weng (2021). *What are Diffusion Models?* (blog).

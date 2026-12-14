# Paper 05: DDIM and Classifier-Free Guidance

**Authors**: Song, Meng, Ermon (ICLR 2021); Ho and Salimans (2022)
**Papers**: [DDIM arXiv:2010.02502](https://arxiv.org/abs/2010.02502), [CFG arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
**Stage**: 2 | **Prereqs**: `04` | **Implement**: `ddim_step`, `cfg_combine`, `Model` (conditional) in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

1. **Slow sampling.** DDPM needs about 1000 network calls per sample because each step assumes a Markov chain.
2. **No control.** An unconditional model cannot be steered. Classifier guidance fixed that but needed a separate noise-robust classifier.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. DDPM training only uses the marginals $q(x_t\mid x_0)$. Many different reverse processes share the same marginals. Pick one that is **deterministic** and lets you **skip steps**.
2. For guidance: train one network both **with** the condition and, randomly, **without** it (condition dropped). At sampling time, extrapolate from the unconditional prediction toward the conditional one.

---

## 3. Mathematical Derivation (Step-by-Step)

### 3.1 DDIM step
Predict the clean sample from the current noisy one:
$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}$$
Then move to an earlier time $s < t$ along the same noise direction (with $\sigma = 0$, deterministic):
$$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s}\,\hat\epsilon$$
Because it is deterministic you can use a sub-sequence of timesteps, for example 20 to 50 steps, with the same trained model.

### 3.2 Classifier-free guidance
Train with condition $c$ replaced by a null token with probability $p_{\text{drop}}$ (for example 0.1). At sampling:
$$\hat\epsilon = \epsilon_\theta(x_t,\varnothing) + w\,\big(\epsilon_\theta(x_t,c) - \epsilon_\theta(x_t,\varnothing)\big)$$
$w=1$ is the plain conditional model; $w>1$ trades diversity for fidelity to $c$.

Intuition: $\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t,\varnothing)$ points toward "more like $c$". Scaling it by $w$ sharpens the conditional distribution roughly as $p(x\mid c)^w / p(x)^{w-1}$.

---

## 4. Tensor Contracts

```
x_t: (B, D)   t: (B,)   cond: (B, C)  (zeros / learned null when dropped)
eps_hat = Model(x_t, t, cond): (B, D)
cfg_combine(eps_uncond, eps_cond, w): (B, D)
ddim_step(x_t, eps_hat, alpha_bar_t, alpha_bar_prev): (B, D)
```

---

## 5. What You Implement Here

- `ddim_step`: $\hat x_0$ then re-noise to the previous level.
- `cfg_combine`: one line, but get the sign and the $w$ right.
- `Model`: conditional MLP that takes `cond` and a normalised timestep.

Lab (`lab/`): 2D multimodal toy and Push-T style sandbox to compare DDPM vs DDIM step counts and see CFG scale effects.

---

## 6. Robot Connection

- DDIM-style few-step sampling is what makes a diffusion policy fast enough for closed loop control.
- CFG-style conditioning shows up in goal- and language-conditioned policies.

---

## 7. Downstream Unlocks

`06` Flow Matching (even fewer steps), `07` Diffusion Policy, `25` pi0.

---

## 8. Self-Check Questions

1. Why can DDIM skip timesteps but DDPM cannot?
2. What does $\sigma=0$ change about the sampler?
3. Write CFG as a gradient of log-probabilities.
4. What happens to diversity as $w$ grows, and why might a policy want $w$ close to 1?
5. Why train one network for both conditional and unconditional?

---

## Further Reading
- Song, Meng, Ermon (2021). *Denoising Diffusion Implicit Models*.
- Ho and Salimans (2022). *Classifier-Free Diffusion Guidance*.
- Dhariwal and Nichol (2021). *Diffusion Models Beat GANs on Image Synthesis* (classifier guidance).

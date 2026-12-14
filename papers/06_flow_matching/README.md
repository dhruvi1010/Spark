# Paper 06: Flow Matching for Generative Modeling

**Authors**: Lipman, Chen, Ben-Hamu, Nickel, Le (ICLR 2023)
**Paper**: [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
**Stage**: 2 | **Prereqs**: `04`, `05` | **Implement**: `cfm_loss`, `euler_sample`, `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Continuous normalizing flows describe generation as an ODE $\dot x = v_\theta(x,t)$ but training them by maximum likelihood meant simulating the ODE (and its divergence) in every step: slow and fragile. Diffusion trains stably but follows **curved** paths, so sampling needs many steps.

---

## 2. The Thought Experiment: "If I Were Inventing It"

I want a velocity field that carries noise to data. What is the simplest path between a noise point $x_0$ and a data point $x_1$? A **straight line**. Along that line the velocity is constant, $x_1-x_0$. So just **regress** the network onto that velocity. No ODE simulation in training at all.

---

## 3. Mathematical Derivation (Step-by-Step)

### 3.1 Conditional path
$$x_t = (1-t)\,x_0 + t\,x_1,\quad t\sim U[0,1],\ x_0\sim\mathcal N(0,I),\ x_1\sim p_{\text{data}}$$
(In the paper's general form the path has a small $\sigma_{\min}$; the optimal-transport version above is what pi0 uses.)

### 3.2 Target and loss
$$u_t = \frac{d x_t}{dt} = x_1 - x_0,\qquad \mathcal L_{\text{CFM}} = \mathbb E\,\big\|v_\theta(x_t,t) - (x_1-x_0)\big\|^2$$

### 3.3 Why this works
Many $(x_0,x_1)$ pairs pass through the same $x_t$. The regression minimiser is the **average** velocity at that point, $\mathbb E[x_1-x_0\mid x_t]$, which is exactly the marginal velocity field that transports $p_0$ to $p_1$. The paper proves that the conditional loss has the same gradients as the (intractable) marginal one.

### 3.4 Sampling
Integrate the ODE from $t=0$ to $1$. Euler with $K$ steps:
$$x_{t+\Delta} = x_t + \Delta\, v_\theta(x_t,t),\quad \Delta = 1/K$$
Straighter paths mean good samples with $K\approx 5$ to $10$.

### 3.5 Relation to DDPM
Same family: DDPM's $\epsilon$-prediction and flow matching's velocity are linear re-parameterisations of each other for a given path. The difference is the **path** (straight vs variance-preserving) and the time convention.

---

## 4. Tensor Contracts

```
x_1: (B, D) data     x_0 ~ N(0, I): (B, D)
t: (B,) in [0, 1]    x_t: (B, D)
v_pred = Model(x_t, t): (B, D)     target: x_1 - x_0: (B, D)
euler_sample(model, shape, steps) -> (B, D)
```
Note time here is continuous in $[0,1]$, not integers as in DDPM.

---

## 5. What You Implement Here

- `cfm_loss(model, x_1)`: sample noise and $t$, build $x_t$, MSE to $x_1-x_0$.
- `euler_sample(model, shape, steps)`: integrate from noise.
- `Model`: MLP velocity net with $t$ concatenated.

Skip adaptive solvers (Dormand-Prince). Lab: Flow vs DDPM action head on Push-T (in `07_diffusion_policy/lab/`).

---

## 6. Robot Connection

This is the generative engine inside **pi0** and **pi0.5**: an action expert predicts velocities for a 50 step action chunk and integrates about 10 Euler steps at inference.

---

## 7. Downstream Unlocks

`07` Diffusion Policy (compare heads), `25` pi0 + FAST, `26` pi0.5 and GR00T N1.

---

## 8. Self-Check Questions

1. What is $u_t$ for the straight path, and why is it independent of $t$?
2. Why is training simulation-free?
3. What does the regression converge to when many $(x_0,x_1)$ share an $x_t$?
4. Why do straight paths allow fewer Euler steps than DDPM paths?
5. Convert an $\epsilon$-prediction network into a velocity prediction for the same path.

---

## Further Reading
- Lipman et al. (2023). *Flow Matching for Generative Modeling*.
- Liu, Gong, Liu (2023). *Flow Straight and Fast: Rectified Flow*.
- Black et al. (2024). *pi0: A Vision-Language-Action Flow Model for General Robot Control*.

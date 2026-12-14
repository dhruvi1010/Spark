# Paper 07: Diffusion Policy: Visuomotor Policy Learning via Action Diffusion

**Authors**: Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song (RSS 2023)
**Paper**: [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
**Stage**: 2 | **Prereqs**: `05`, `06` | **Implement**: transformer action denoiser `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Behavior cloning with an MSE head predicts the **mean** action. If demonstrations are multimodal (go left or right around an obstacle) the mean goes straight into it. Mixture and energy-based heads exist but are hard to train. Single-step policies also jitter and lack temporal consistency.

---

## 2. The Thought Experiment: "If I Were Inventing It"

A diffusion model can represent any multimodal distribution. So make the **distribution over action sequences given the observation** the thing we model:
1. Predict a **chunk** of future actions, not one, so the plan is temporally consistent.
2. Condition denoising on recent observations (images and robot state).
3. Execute only the first part of the chunk, then re-plan (**receding horizon**).

---

## 3. Mathematical Derivation (Step-by-Step)

Actions $A_t = (a_t,\dots,a_{t+T_p-1})$, observations $O_t$ (last $T_o$ frames).

Training (DDPM form):
$$\mathcal L = \mathbb E_{k,\epsilon}\Big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_k}A^0 + \sqrt{1-\bar\alpha_k}\epsilon,\ k,\ O_t\big)\Big\|^2$$
Inference: start from $A^K\sim\mathcal N(0,I)$ and denoise to $A^0$ with $O_t$ held fixed.

Two denoiser backbones in the paper: 1D temporal CNN with FiLM conditioning, and a **transformer** decoder where the noisy actions are queries that cross-attend to observation tokens. This repo implements the transformer version, which connects directly to `01`.

Swap the loss for the flow matching loss from `06` and you get the pi0-style action head.

---

## 4. Tensor Contracts

```
noisy_actions: (B, T_p, action_dim)
t:             (B,)  diffusion step
obs:           (B, T_o, obs_dim)
memory = [time_token ; obs_proj(obs)]: (B, 1 + T_o, D)
tgt    = act_proj(noisy_actions) + pos_emb: (B, T_p, D)
TransformerDecoder(tgt, memory) -> head -> (B, T_p, action_dim)   # predicted noise
```

---

## 5. What You Implement Here

`Model`: observation projection, action projection, timestep token, learned position embedding over the horizon, a `TransformerDecoder` (self-attention over actions, cross-attention to observations), linear head.

Lab (`lab/`): Flow-matching vs DDPM action head on Push-T, comparing success and number of integration steps.

---

## 6. Robot Connection

- The basis of ACT-style chunking, Octo's diffusion head, pi0's action expert, and NoMaD (extras).
- Receding horizon is why action chunks matter for latency: one inference gives many control steps.

---

## 7. Downstream Unlocks

`17` ACT / ALOHA, `18` UMI, `24` Octo, `25` pi0, extras `E02` NoMaD and `E08` Reactive Diffusion Policy.

---

## 8. Self-Check Questions

1. Why does an MSE head fail on multimodal demonstrations? Sketch the two-mode case.
2. Why predict a chunk of $T_p$ actions but execute only $T_a < T_p$?
3. In the transformer variant, which tensors are queries and which are keys and values?
4. How does the time budget change if you use 10 flow steps instead of 100 diffusion steps?
5. What breaks if observation history $T_o$ is too short for a contact-rich task?

---

## Further Reading
- Chi et al. (2023). *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*.
- Zhao et al. (2023). *ACT / ALOHA* (paper `17`) for the chunking idea.
- Sridhar et al. (2024). *NoMaD* (extra `E02`).

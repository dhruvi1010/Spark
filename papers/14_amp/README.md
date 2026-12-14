# Paper 14: AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control

**Authors**: Xue Bin Peng, Ze Ma, Pieter Abbeel, Sergey Levine, Angjoo Kanazawa (SIGGRAPH 2021)
**Paper**: [arXiv:2104.02180](https://arxiv.org/abs/2104.02180)
**Stage**: 4 | **Prereqs**: `08`, `10` | **Implement**: discriminator, style reward, combined task and style RL

---

## 1. The Historical Breaking Point (What Broke Before This?)

Hand-written reward terms produce robots that reach the goal with ugly, energy-wasteful, unnatural gaits. Pure motion imitation (DeepMimic) needs phase variables and one carefully designed reward per clip, and does not mix with a new task goal.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Instead of comparing the policy to a specific reference frame, ask a **discriminator**: "does this state transition look like it came from the motion dataset?" Use the discriminator's output as a learned style reward and add it to the task reward. This is GAN-style training with RL as the generator.

---

## 3. Mathematical Derivation (Step-by-Step)

Discriminator $D_\psi(s_t,s_{t+1})$ trained with a least-squares GAN loss plus a gradient penalty on real samples:
$$\min_\psi\ \mathbb E_{d^M}\big[(D(s,s')-1)^2\big] + \mathbb E_{d^\pi}\big[(D(s,s')+1)^2\big] + \frac{w_{gp}}{2}\,\mathbb E_{d^M}\big\|\nabla D\big\|^2$$
Style reward from the discriminator:
$$r^S_t = \max\big[0,\ 1-0.25\,(D(s_t,s_{t+1})-1)^2\big]$$
Total reward, optimised with PPO:
$$r_t = w^G r^G_t + w^S r^S_t$$
Observations for $D$ use only features present in the motion data (joint angles, velocities, root height), not the full simulator state. The dataset can be unstructured motion clips with no labels or phase.

---

## 4. Tensor Contracts

```
transition: (B, 2 * feat_dim)   expert batch from dataset, policy batch from replay
D -> scalar (B,)     style reward (B,)     task reward (B,)
total reward fed to PPO: (T, N_envs)
```

---

## 5. What You Implement Here

`Discriminator` (MLP), `amp_losses` (LSGAN plus gradient penalty), `style_reward`, and a replay buffer of policy transitions. Sanity test: train the discriminator to separate two distributions, verify the gradient penalty term is finite and the style reward lies in $[0,1]$. Sim test: add a style reward from a short trot clip to the rough-terrain quadruped task and compare gait smoothness and torque cost.

---

## 6. Robot Connection

Standard tool to get natural looking, lower-energy gaits on legged robots and humanoids without per-clip tuning.

---

## 7. Downstream Unlocks

`16` DeepMimic (the explicit-tracking alternative), `15` humanoid control, extra `E05`.

---

## 8. Self-Check Questions

1. Why feed the discriminator transitions $(s,s')$ and not single states?
2. What does the gradient penalty prevent?
3. Why is the style reward clipped to $[0,1]$?
4. How do you choose $w^G$ vs $w^S$ and what does each extreme do?
5. Where does AMP fail: when the dataset cannot do the task?

---

## Further Reading
- Peng et al. (2021). *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control*.
- Escontrela et al. (2022). *Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions*.
- Goodfellow et al. (2014); Mao et al. (2017) for GAN and LSGAN.

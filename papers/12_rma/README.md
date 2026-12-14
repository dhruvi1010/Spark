# Paper 12: RMA: Rapid Motor Adaptation for Legged Robots

**Authors**: Ashish Kumar, Zipeng Fu, Deepak Pathak, Jitendra Malik (RSS 2021)
**Paper**: [arXiv:2107.04034](https://arxiv.org/abs/2107.04034)
**Stage**: 4 | **Prereqs**: `11` | **Implement**: environment encoder, adaptation module, two-phase training

---

## 1. The Historical Breaking Point (What Broke Before This?)

A single policy robust to every randomised parameter is conservative. A policy that identifies the terrain and payload and adapts would walk better. Classical system identification is slow and not integrated with the policy.

---

## 2. The Thought Experiment: "If I Were Inventing It"

In simulation we **know** the environment parameters $e_t$ (friction, payload, motor strength, terrain). Give them to the policy as privileged information and it learns an excellent adaptive gait. But the real robot does not have $e_t$. However the robot's own recent **history** of states and actions carries it implicitly: how the legs responded to commands reveals friction and load. So train a second network to **estimate** the latent from history.

---

## 3. Key Ideas (Step-by-Step)

### Phase 1: base policy with privileged info
$$z_t = \mu(e_t),\qquad a_t = \pi(x_t, a_{t-1}, z_t)$$
Train $\pi$ and the encoder $\mu$ jointly with PPO in simulation. $e_t$ includes friction, mass, COM, motor strength, local terrain height.

### Phase 2: adaptation module
Train $\phi$ on the last $k$ steps of state-action history to predict the latent:
$$\hat z_t=\phi(x_{t-k:t-1},a_{t-k:t-1}),\qquad \mathcal L=\|\hat z_t - z_t\|^2$$
using rollouts of the frozen policy (supervised, no RL). At deployment: $a_t=\pi(x_t,a_{t-1},\hat z_t)$.

### Why two phases
Estimating $e_t$ directly then planning is harder than learning a compact latent that is only as detailed as the policy needs. Phase 2 is on-policy supervised learning and is cheap.

The deployed policy runs at 100 Hz for the base policy and about 10 Hz for the adaptation module in the paper.

---

## 4. Tensor Contracts

```
e_t: (B, e_dim)   encoder mu -> z: (B, 8)
x_t: (B, obs_dim)  a_{t-1}: (B, act_dim)
policy(x_t, a_{t-1}, z) -> action (B, act_dim)
history: (B, k, obs_dim + act_dim) -> 1D conv / MLP phi -> z_hat: (B, 8)
```

---

## 5. What You Implement Here

`EnvEncoder`, `AdaptationModule`, and the two training loops. Sanity test: with a synthetic environment where the latent affects the next state linearly, the adaptation module should recover it from a short history. Sim test: DR width sweep and adaptation vs no adaptation on friction and payload changes.

---

## 6. Robot Connection

The standard template for "teacher with privileged information, student with history". Reappears in `13` and in humanoid pipelines.

---

## 7. Downstream Unlocks

`13` perceptive locomotion (teacher-student with vision), `15` humanoid next-token prediction, and real-world adaptation in the capstone.

---

## 8. Self-Check Questions

1. Why is the latent $z$ better than predicting $e$ itself?
2. What is the training distribution mismatch between Phase 1 and Phase 2, and how is it handled?
3. Why not train everything end-to-end with a history encoder and PPO?
4. What does the history window length trade off?
5. Which environment factors can history NOT reveal?

---

## Further Reading
- Kumar et al. (2021). *RMA: Rapid Motor Adaptation for Legged Robots*.
- Chen et al. (2020). *Learning by Cheating* (privileged teacher idea).

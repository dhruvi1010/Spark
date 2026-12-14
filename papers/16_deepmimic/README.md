# Paper 16: DeepMimic: Example-Guided Deep RL of Physics-Based Character Skills

**Authors**: Xue Bin Peng, Pieter Abbeel, Sergey Levine, Michiel van de Panne (SIGGRAPH 2018)
**Paper**: [arXiv:1804.02717](https://arxiv.org/abs/1804.02717)
**Stage**: 5 | **Prereqs**: `08`, `14` | **Implement**: phase-conditioned imitation reward, reference state initialisation, early termination

---

## 1. The Historical Breaking Point (What Broke Before This?)

Reward engineering for acrobatic or humanlike skills (backflips, spin kicks, walking in a specific style) is brutal. Kinematic motion playback ignores physics. Plain RL from scratch rarely finds such skills.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Give the policy a **reference motion** and reward it for tracking it. Also tell it **where it is in the clip** via a phase variable. To make training work in practice: start episodes from random points of the reference (so the agent sees good states everywhere), and end the episode as soon as the character falls.

---

## 3. Mathematical Derivation (Step-by-Step)

Imitation reward from the reference $(\hat q,\hat{\dot q},\hat x_{ee},\hat x_{com})$ at phase $\phi$:
$$r^I = w_p\,r^p + w_v\,r^v + w_e\,r^e + w_c\,r^c$$
$$r^p = \exp\Big(-2\sum_j\|\hat q_j - q_j\|^2\Big),\qquad r^e = \exp\Big(-40\sum_e\|\hat p_e - p_e\|^2\Big)$$
(and similar for velocities and centre of mass). Weights in the paper: $0.65, 0.1, 0.15, 0.1$.
Task reward $r^G$ (for example reach a target) added: $r=w^I r^I + w^G r^G$.

Two tricks that matter more than they look:
1. **Reference State Initialisation (RSI)**: reset to a random phase and the reference state at that phase.
2. **Early termination (ET)**: end the episode when the body falls or is far from the reference.

Policy input: state, phase $\phi\in[0,1]$, and optionally the goal. Action: PD target angles. Training with PPO.

---

## 4. Tensor Contracts

```
state: (B, s_dim)  phase: (B, 1)  goal: (B, g_dim)
reference at phase: q_hat (B, J), qd_hat (B, J), ee_hat (B, E, 3), com_hat (B, 3)
r_pos, r_vel, r_ee, r_com: (B,)   total reward: (B,)
```

---

## 5. What You Implement Here

`reference_at_phase` (interpolate a clip), the four imitation reward terms, RSI sampler, and ET rule. Sanity test: perfect tracking returns reward 1; moving one joint away reduces the position term exponentially. Sim test (`sim/`): Unitree G1 / H1 standing and walking in MuJoCo or Isaac Lab.

---

## 6. Robot Connection

The basis of whole-body humanoid tracking (motion retargeting to G1 or H1) and of general motion tracking controllers.

---

## 7. Downstream Unlocks

`15` humanoid control, humanoid foundation models in `26` (GR00T) and the capstone.

---

## 8. Self-Check Questions

1. Why exponentials of squared errors and not raw negative errors?
2. What does RSI fix about exploration?
3. What does early termination do to the value function?
4. Why include a phase variable and what if the policy drifts out of sync?
5. How does AMP (`14`) remove the need for a phase variable?

---

## Further Reading
- Peng et al. (2018). *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills*.
- Peng et al. (2021). *AMP* (paper `14`).
- Cheng et al. (2024). *Expressive Whole-Body Control for Humanoid Robots*.

# Paper 09: Soft Actor-Critic (SAC)

**Authors**: Haarnoja, Zhou, Abbeel, Levine (ICML 2018)
**Paper**: [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
**Stage**: 3 | **Prereqs**: `08` | **Implement**: twin critics, squashed Gaussian actor, temperature (placeholder in `model.py` to fill)

---

## 1. The Historical Breaking Point (What Broke Before This?)

On-policy methods like PPO throw away data after each update, which is expensive on real robots. DDPG is off-policy but brittle: deterministic policy, sensitive hyperparameters, overestimated Q-values, poor exploration.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. Be off-policy: store everything in a replay buffer.
2. Reward **entropy** too, so the policy stays stochastic, explores, and keeps multiple solutions alive.
3. Use **two** critics and take the minimum to fight overestimation.
4. Let the entropy weight $\alpha$ adapt automatically toward a target entropy so you do not hand-tune it.

---

## 3. Mathematical Derivation (Step-by-Step)

Maximum-entropy objective:
$$J(\pi)=\sum_t \mathbb E\big[r(s_t,a_t) + \alpha\,\mathcal H(\pi(\cdot|s_t))\big]$$

Critic target with target networks $\bar Q$ and next action $a'\sim\pi(\cdot|s')$:
$$y = r + \gamma(1-d)\Big(\min_{i}\bar Q_i(s',a') - \alpha\log\pi(a'|s')\Big),\qquad L_Q=\sum_i\mathbb E(Q_i(s,a)-y)^2$$

Actor via the **reparameterisation trick** $a = \tanh(\mu_\phi(s) + \sigma_\phi(s)\xi)$, $\xi\sim\mathcal N(0,I)$:
$$L_\pi = \mathbb E\big[\alpha\log\pi_\phi(a|s) - \min_i Q_i(s,a)\big]$$
Log-prob needs the tanh correction: $\log\pi(a|s)=\log\mathcal N(u)-\sum\log(1-\tanh^2 u)$.

Temperature: $L_\alpha = \mathbb E[-\alpha(\log\pi(a|s)+\bar{\mathcal H})]$ with target $\bar{\mathcal H}=-\dim(\mathcal A)$.
Target nets: Polyak $\bar\theta\leftarrow \tau\theta+(1-\tau)\bar\theta$, $\tau\approx0.005$.

---

## 4. Tensor Contracts

```
batch: s (B, S), a (B, A), r (B,), s' (B, S), d (B,)
actor(s) -> mean (B, A), log_std (B, A) -> a_sample (B, A), logp (B,)
Q_i(s, a) -> (B,)   i in {1, 2}
y: (B,) computed under torch.no_grad()
```

---

## 5. What You Implement Here

`Actor` (squashed Gaussian + log-prob correction), `Critic` x2, `update()` with target network Polyak averaging, learnable `log_alpha`. **Gradient audit matters here**: target critics must receive no gradients and actor updates must not leak into critic parameters.

---

## 6. Robot Connection

Sample efficient fine-tuning on real hardware, and the entropy idea reappears in RL fine-tuning of generalist policies.

---

## 7. Downstream Unlocks

Offline and off-policy RL fine-tuning (beyond this course), `20` RialTo-style RL refinement in a digital twin.

---

## 8. Self-Check Questions

1. Why take the min of two critics?
2. Why does the tanh squashing change the log-probability?
3. What does the reparameterisation trick buy you over the score-function gradient?
4. How is the target entropy chosen and what does $\alpha$ do when entropy is below it?
5. Compare sample efficiency vs wall-clock with PPO in massive parallel sim. Which wins and why?

---

## Further Reading
- Haarnoja et al. (2018). *Soft Actor-Critic* and (2019) *SAC Algorithms and Applications*.
- Fujimoto et al. (2018). *TD3* for the clipped double-Q idea.
- CleanRL `sac_continuous_action.py`.

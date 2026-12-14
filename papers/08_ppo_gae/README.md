# Paper 08: Proximal Policy Optimization (PPO) with GAE

**Authors**: Schulman, Wolski, Dhariwal, Radford, Klimov (2017); Schulman, Moritz, Levine, Jordan, Abbeel (GAE, 2015)
**Papers**: [PPO arXiv:1707.06347](https://arxiv.org/abs/1707.06347), [GAE arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
**Stage**: 3 | **Prereqs**: `01` | **Implement**: actor-critic, GAE, clipped loss in `model.py` (currently a placeholder to fill)

---

## 1. The Historical Breaking Point (What Broke Before This?)

Vanilla policy gradient has high variance and one bad step can wreck the policy because the data it was collected from is no longer on-policy. TRPO constrains each update with a KL trust region but needs second-order machinery (conjugate gradient, line search). DQN-style methods do not handle continuous actions well.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. Take many gradient steps on one batch to use data efficiently, but **do not let the new policy drift far** from the one that collected it.
2. Measure drift with the probability ratio $r = \pi_\theta(a|s)/\pi_{\text{old}}(a|s)$.
3. If $r$ leaves $[1-\epsilon, 1+\epsilon]$ in the direction that would increase the objective, **clip** it so there is no incentive to go further. First-order only.
4. Reduce advantage variance by blending $n$-step returns with a decay $\lambda$ (GAE).

---

## 3. Mathematical Derivation (Step-by-Step)

### 3.1 GAE
TD residual $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$. Then
$$\hat A_t = \sum_{l\ge 0}(\gamma\lambda)^l\,\delta_{t+l}$$
computed backwards in one pass: $\hat A_t = \delta_t + \gamma\lambda(1-d_t)\hat A_{t+1}$.
$\lambda=0$: low variance, biased. $\lambda=1$: Monte Carlo, unbiased, high variance. Typical $\gamma=0.99$, $\lambda=0.95$. Returns for the critic: $\hat R_t = \hat A_t + V(s_t)$.

### 3.2 Clipped objective
$$L^{\text{CLIP}} = \mathbb E\Big[\min\big(r_t\hat A_t,\ \text{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big]$$
Full loss: $-L^{\text{CLIP}} + c_v\,(V_\theta-\hat R)^2 - c_e\,\mathcal H[\pi_\theta]$.

### 3.3 Practical details that matter
- Normalise advantages per mini-batch.
- Gaussian policy with state-independent log-std for continuous control; tanh or clipping on actions.
- Several epochs over the rollout in mini-batches; stop early if approximate KL gets large.
- Orthogonal init, observation normalisation, gradient clipping.

---

## 4. Tensor Contracts

```
rollout: obs (T, N, obs_dim), act (T, N, act_dim), logp (T, N), rew (T, N), done (T, N), value (T+1, N)
GAE -> adv (T, N), ret (T, N)
policy(obs) -> mean (B, act_dim), log_std (act_dim,)   value(obs) -> (B,)
loss: scalar
```

---

## 5. What You Implement Here

`Model` actor-critic, `compute_gae`, `ppo_loss`. Verify GAE against a hand computed 3-step example. Sanity check: single-batch overfit of the value head. Lab (`sim/` in `09_sac`): CleanRL-style PPO and SAC on MuJoCo.

Read alongside: CleanRL `ppo_continuous_action.py`, Hugging Face Deep RL Course PPO unit.

---

## 6. Robot Connection

PPO with massive parallel simulation is how nearly all legged locomotion policies are trained (`10`, `12`, `13`, `15`).

---

## 7. Downstream Unlocks

`09` SAC, `10` parallel locomotion, `14` AMP, `16` DeepMimic, `20` RialTo.

---

## 8. Self-Check Questions

1. Why does clipping remove the incentive to move $r$ outside $[1-\epsilon,1+\epsilon]$ but only on one side?
2. Show GAE as an exponentially weighted sum of $n$-step advantages.
3. What does $\lambda$ trade off?
4. Why normalise advantages but not rewards inside the loss?
5. Why does the done mask matter in the GAE recursion?

---

## Further Reading
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*.
- Schulman et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*.
- Huang et al. (2022). *The 37 Implementation Details of PPO* (ICLR blog track).

# Paper 11: Domain Randomization and Actuator Modeling

**Authors**: Tobin et al. (2017); Hwangbo, Lee, Dosovitskiy, Bellicoso, Tsounis, Koltun, Hutter (Science Robotics 2019)
**Papers**: [Domain Randomization arXiv:1703.06907](https://arxiv.org/abs/1703.06907), [Agile and Dynamic Motor Skills arXiv:1901.08652](https://arxiv.org/abs/1901.08652)
**Stage**: 4 | **Prereqs**: `10` | **Implement**: randomisation config + actuator network

---

## 1. The Historical Breaking Point (What Broke Before This?)

Policies trained in simulation exploit simulator quirks and fail on hardware: the **reality gap**. Two separate sources: (a) parameters we get wrong (mass, friction, latency), (b) dynamics we do not model at all (motor, gearbox, battery sag).

---

## 2. The Thought Experiment: "If I Were Inventing It"

- For unknown parameters: do not pick one value, sample many. If the policy works across the whole range, the real world is "just another sample".
- For unmodeled hardware: **measure** it. Collect torque and position data on the real actuator and fit a small neural network that predicts torque from recent joint position and velocity history. Put that network in the simulator.

---

## 3. Key Ideas (Step-by-Step)

### 3.1 Domain randomization
Sample parameters $\xi\sim p(\xi)$ per environment per episode: ground friction, restitution, link masses and COM shifts, motor strength, PD gains, control latency, observation noise, push disturbances. Train $\pi$ to maximise $\mathbb E_{\xi}[J(\pi,\xi)]$.
Too narrow: does not cover reality. Too wide: policy becomes overly conservative or unlearnable. Use randomisation sweeps.

### 3.2 Actuator network
$$\tau_t = f_\phi\big(e_t,\ e_{t-1},\ e_{t-2},\ \dot q_t,\ \dot q_{t-1},\ \dot q_{t-2}\big),\quad e = q^{\text{target}} - q$$
Fit $\phi$ by supervised regression on real motor logs, then use $f_\phi$ in place of the idealised PD torque during training.

### 3.3 Practical checklist
Latency is a parameter, not a detail. Randomise observation delay by 0 to 2 control steps. Log which parameter range each failure comes from.

---

## 4. Tensor Contracts

```
history: (N_envs, 3, 2) of (pos_error, vel) per joint  -> actuator net (N_envs * 12, 6) -> torque (N_envs, 12)
randomization params: dict of (N_envs,) or (N_envs, k) tensors resampled at reset
```

---

## 5. What You Implement Here

`DomainRandomizer` (ranges, sampling, per-env resample at reset) and `ActuatorNet` (MLP on a 3-step history, trained on synthetic data from a "true" motor model that includes friction and delay). Sim test (`12_rma/sim/`): sweep randomisation width and plot return and failure rate.

---

## 6. Robot Connection

Every real-robot deployment of an RL policy relies on both ideas, even when quietly.

---

## 7. Downstream Unlocks

`12` RMA (adapt online instead of being robust to everything), `13`, `15`, and Real2Sim2Real in `19` and `20`.

---

## 8. Self-Check Questions

1. Why can too much randomisation hurt?
2. What data do you need to fit an actuator net and why a history window?
3. How would you test whether latency randomisation matters?
4. Domain randomization vs system identification: when is each better?
5. Why is a failure at a specific parameter range more useful than an average return?

---

## Further Reading
- Tobin et al. (2017). *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*.
- Hwangbo et al. (2019). *Learning Agile and Dynamic Motor Skills for Legged Robots*.
- Peng et al. (2018). *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*.

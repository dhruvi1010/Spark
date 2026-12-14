# Paper 10: Learning to Walk in Minutes Using Massively Parallel Deep RL

**Authors**: Nikita Rudin, David Hoeller, Philipp Reist, Marco Hutter (CoRL 2021)
**Paper**: [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
**Stage**: 4 | **Prereqs**: `08` | **Implement**: parallel env interface, terrain curriculum, PPO tuned for thousands of envs

---

## 1. The Historical Breaking Point (What Broke Before This?)

Legged locomotion policies took hours to days of training on CPU simulators, so iteration on rewards and terrains was painfully slow.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Put **physics and RL on the same GPU**. Simulate thousands of robots at once, keep observations and actions as GPU tensors, and never copy through the CPU. PPO then sees an enormous batch per update. Add a terrain curriculum so robots that succeed are moved to harder ground.

---

## 3. Key Ideas (Step-by-Step)

1. **Thousands of environments** on one GPU (about 4096 in the paper) with fixed episode length, so each PPO iteration is short (about 24 steps per env).
2. **Large batch PPO**: batch size is $N_{\text{envs}}\times T$; fewer, larger minibatches; adapted learning rate by KL.
3. **Termination handling**: separate true terminations (fall) from time-outs, and bootstrap the value on time-outs (otherwise the critic learns that time running out is bad).
4. **Game-inspired curriculum**: terrain grid with difficulty rows; robots that walk far enough are promoted, those that fail are demoted.
5. **Reward design**: track commanded base velocity, penalise torque, joint acceleration, action rate, and foot slip.
6. **Sim-to-real** for ANYmal: observation noise, random pushes, friction randomisation (see `11`).

---

## 4. Tensor Contracts

```
obs: (N_envs, obs_dim)   obs_dim ~ base lin/ang vel, gravity vector, commands, joint pos/vel, last action (+ height scan)
act: (N_envs, 12) joint position targets -> PD controller -> torques
rollout buffer: (T, N_envs, ...)    minibatch = flatten (T * N_envs) -> K minibatches
```

---

## 5. What You Implement Here

A minimal vectorised env interface (reset, step, auto-reset, time-out bootstrap), a terrain-level update rule, and the reward terms as separate functions. Sim test (`sim/`): quadruped (Go2 or ANYmal) PPO in MJX or Isaac Lab. Report time to first stable walk, plot reward vs wall-clock for 256, 1024, 4096 envs.

Tools to try: MJX / MuJoCo Playground, MJ Lab, Isaac Lab (4090 box).

---

## 6. Robot Connection

The recipe behind most open legged-robot RL pipelines today. Everything in `11` to `16` builds on it.

---

## 7. Downstream Unlocks

`11` domain randomisation, `12` RMA, `13` perceptive locomotion, `14` AMP, `15` humanoids, extra `E05` Robot Parkour.

---

## 8. Self-Check Questions

1. Why does a larger number of envs not simply replace more PPO epochs?
2. What bias appears if time-outs are treated as terminal states?
3. How does the terrain curriculum decide promotion and demotion?
4. Which reward terms fight each other, and how do you debug that?
5. What is the bottleneck once physics is on the GPU?

---

## Further Reading
- Rudin et al. (2022). *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*.
- Makoviychuk et al. (2021). *Isaac Gym*.
- Zakka et al. (2025). *MuJoCo Playground*.

# Paper 20: RialTo: Reconciling Reality through Simulation (Real-to-Sim-to-Real)

**Authors**: Marcel Torne, Anthony Simeonov, Zechu Li, April Chan, Tao Chen, Abhishek Gupta, Pulkit Agrawal (RSS 2024)
**Paper**: [arXiv:2403.03949](https://arxiv.org/abs/2403.03949)
**Stage**: 7 | **Prereqs**: `08`, `19` | **Implement**: digital twin interface, RL refinement of an imitation policy, inverse distillation

---

## 1. The Historical Breaking Point (What Broke Before This?)

Imitation policies trained on a few real demonstrations are brittle to object pose, lighting and clutter. Collecting hundreds of real demos is slow. Pure sim-to-real needs hand-built simulations of every scene, and the reality gap bites.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Build a **digital twin of the exact scene** from a short phone scan, then do the cheap, parallel, safe RL in that twin. Then bring the improved behaviour back to the real world. Real data tells the twin what to do, the twin tells the real policy how to be robust.

---

## 3. Key Ideas (Step-by-Step)

1. **Scan**: capture the scene (phone video) and reconstruct geometry and appearance (Gaussian splatting, paper `19`, or NeRF plus mesh).
2. **Twin**: annotate articulated parts and add physical parameters (a drawer joint, a mug mass) so the scene is simulated in a physics engine.
3. **Seed demos**: a handful of real demonstrations, replayed or re-collected in the twin.
4. **RL fine-tuning in sim**: start from a behavior-cloning policy and refine with RL (PPO from `08`) under randomised object poses and sensor noise. Sparse reward (task success).
5. **Inverse distillation**: generate many successful trajectories from the RL policy, with rendered images, and distill them into a vision-based policy (for example Diffusion Policy) that acts on real camera input.
6. **Deploy** the distilled policy on the real robot.

---

## 4. Tensor Contracts

```
real scan -> twin: meshes + articulation (URDF / MJCF) + Gaussian splat for rendering
state-based RL policy: (N_envs, s_dim) -> (N_envs, a_dim)
rendered obs: (B, 3, H, W)   distilled policy -> action chunk (B, T_p, a_dim)
```

---

## 5. What You Implement Here

A `DigitalTwin` interface (load mesh and joint spec, randomise pose, render), an RL refinement loop starting from a BC policy, and a data generator for distillation. Sim test (`sim/`): phone scan of a small tabletop scene to MuJoCo twin to PPO refinement; compare success under pose randomisation before and after.

---

## 6. Robot Connection

The practical Real2Sim2Real recipe for manipulation with minimal real data. Also the loop to use for evaluating locomotion in a scanned environment.

---

## 7. Downstream Unlocks

Capstone options (`capstone/`), and extension of `18` UMI data with sim-generated robustness.

---

## 8. Self-Check Questions

1. Why start RL from a behaviour-cloned policy instead of from scratch?
2. What does the digital twin need to get right physically to transfer?
3. Why distill into a vision policy and not deploy the state-based RL policy?
4. How do randomisation and scan accuracy interact?
5. Where does Real2Sim2Real fail: deformables, contacts, lighting?

---

## Further Reading
- Torne et al. (2024). *Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation*.
- Kerbl et al. (2023). *3D Gaussian Splatting* (paper `19`).
- Chi et al. (2023). *Diffusion Policy* (paper `07`).

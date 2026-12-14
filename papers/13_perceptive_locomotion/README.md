# Paper 13: Teacher-Student and Perceptive Quadruped Locomotion

**Authors**: Lee, Hwangbo, Wellhausen, Koltun, Hutter (Science Robotics 2020); Miki, Lee, Hwangbo, Wellhausen, Koltun, Hutter (Science Robotics 2022)
**Papers**: [Lee 2020 arXiv:2010.11251](https://arxiv.org/abs/2010.11251), [Miki 2022 arXiv:2201.08117](https://arxiv.org/abs/2201.08117)
**Stage**: 4 | **Prereqs**: `12` | **Implement**: privileged teacher, proprioceptive student, attentive terrain encoder

---

## 1. The Historical Breaking Point (What Broke Before This?)

Blind (proprioception only) policies can climb gently, but stairs, gaps and steps need to be **seen** before the foot lands. Training directly from noisy depth or height scans with RL is slow and unstable.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. **Teacher**: in simulation give the policy perfect terrain information and privileged state. RL solves it easily.
2. **Student**: only has what the robot has: proprioceptive history, plus an imperfect height map. Train it by **imitating the teacher** (supervised learning, DAgger style) rather than by RL.
3. **Robustness to bad perception**: when the height map is wrong (slip, occlusion, noise) the policy should fall back to proprioception. Learn how much to trust each source.

---

## 3. Key Ideas (Step-by-Step)

- **Lee 2020**: teacher policy with privileged terrain info trained by RL; student trained on proprioceptive history by supervised distillation; zero-shot transfer to ANYmal on mountain and snow terrain.
- **Miki 2022**: add an exteroceptive branch. A belief encoder fuses proprioceptive latent and a height-map latent with a gated recurrent unit, and an attention-style gate weighs the two. Training uses terrain with randomly corrupted height maps (offsets, holes, noise) so the gate learns when to ignore vision.
- **Loss**: student action imitation $\|a_S - a_T\|^2$ plus reconstruction of privileged terrain latents. Students are rolled out so data covers their own state distribution (DAgger).

---

## 4. Tensor Contracts

```
proprio history: (B, k, P)      height scan: (B, n_points)  (e.g. 208 or a 2D grid)
exteroceptive encoder -> (B, d_e)       proprio encoder -> (B, d_p)
belief = GRU(gate(d_e, d_p)): (B, d_b)
action: (B, 12)
teacher action target: (B, 12)
```

---

## 5. What You Implement Here

`PrivilegedTeacher`, `Student` with a recurrent belief encoder and a learnable gate, and a DAgger loop that mixes teacher and student rollouts. Sanity test: when exteroception is corrupted at test time, a gated student should lose less return than one that always trusts vision. Sim test (`14_amp/sim/`): rough-terrain quadruped with proprioceptive history.

---

## 6. Robot Connection

The reference approach for stairs, rubble and parkour (extra `E05`), and the template for vision-conditioned humanoid control.

---

## 7. Downstream Unlocks

`14` AMP, `15` humanoid, extra `E05` Robot Parkour Learning.

---

## 8. Self-Check Questions

1. Why distil a teacher with supervised learning instead of running RL on the student directly?
2. What is DAgger and why does the student need its own state distribution?
3. How does the gate help when the height map is wrong?
4. What privileged information is safe to give the teacher and what is not realistic to estimate?
5. How would you inject realistic perception noise in sim?

---

## Further Reading
- Lee et al. (2020). *Learning Quadrupedal Locomotion over Challenging Terrain*.
- Miki et al. (2022). *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild*.
- Ross et al. (2011). *A Reduction of Imitation Learning to No-Regret Online Learning* (DAgger).

# Paper 15: Humanoid Locomotion as Next Token Prediction

**Authors**: Ilija Radosavovic, Jarod Rajasegaran, Baifeng Shi, Bike Zhang, Sarthak Kamat, Koushil Sreenath, Trevor Darrell, Jitendra Malik (2024)
**Paper**: [arXiv:2402.19469](https://arxiv.org/abs/2402.19469)
**Stage**: 5 | **Prereqs**: `01`, `10` | **Implement**: causal transformer over (observation, action) tokens with masked modality

---

## 1. The Historical Breaking Point (What Broke Before This?)

Humanoid locomotion policies are usually small MLPs or RNNs trained with RL on rewards, and cannot directly use the huge amount of data without action labels (video, motion capture, and imperfect RL rollouts).

---

## 2. The Thought Experiment: "If I Were Inventing It"

Treat control like language modelling. A trajectory is a sequence $o_1, a_1, o_2, a_2,\dots$. Train a causal transformer to predict the next token. For data **without** actions, mask the action tokens and still predict the next observation. Actions then come out of the same model.

---

## 3. Key Ideas (Step-by-Step)

1. **Tokens**: each observation (proprioception) and each action is linearly embedded to $D$; interleave them in time order.
2. **Objective**: next-token prediction with an MSE head, causal attention (paper `01`).
3. **Modality-aligned prediction** and **masked actions**: for trajectories where actions are unknown (human video keypoints, MoCap), feed a learned mask token in place of $a_t$ and only compute loss on observations.
4. **Data sources**: neural-network rollouts from a prior RL policy, model-based controller rollouts, human MoCap, and YouTube video poses.
5. **Deployment**: the transformer runs causally with a KV cache at control rate; context length is a rolling window.
6. Trained in simulation on a large corpus, deployed zero-shot on a real humanoid in San Francisco streets in the paper.

---

## 4. Tensor Contracts

```
obs: (B, T, obs_dim)   act: (B, T, act_dim)
tokens: interleave -> (B, 2T, D) with a modality embedding
causal transformer -> (B, 2T, D)
heads: obs-head predicts o_{t+1}, act-head predicts a_t   loss masked where action unknown
```

---

## 5. What You Implement Here

`Tokenizer` (linear embeddings, interleave, modality embeddings, learned mask token), reuse of the paper `01` causal block, and a masked loss. Sanity test: with the action token masked, the model must still decrease the observation loss; causality test as in `01`. Sim test: roll out a PPO policy from `10` as the data source.

---

## 6. Robot Connection

Shows that robot control can ride the transformer scaling recipe, which is exactly the move made by Octo, OpenVLA, pi0 and GR00T.

---

## 7. Downstream Unlocks

`16` DeepMimic motion data, `17` ACT, `23` to `26` robot foundation models.

---

## 8. Self-Check Questions

1. Why interleave observation and action tokens and what does the modality embedding add?
2. How does the masked-action loss use data that has no actions?
3. What is the relation between context length and the robot's effective memory?
4. What are the failure modes of imitating RL rollouts for a student that is a transformer?
5. How does inference latency scale with context length and how does the KV cache help?

---

## Further Reading
- Radosavovic et al. (2024). *Humanoid Locomotion as Next Token Prediction*.
- Chen et al. (2021). *Decision Transformer*.
- Radosavovic et al. (2023). *Real-World Humanoid Locomotion with Reinforcement Learning* (Science Robotics, 2024).

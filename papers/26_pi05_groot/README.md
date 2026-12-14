# Paper 26: pi0.5 and GR00T N1: Open-World and Dual-System VLAs

**Authors**: Physical Intelligence (pi0.5, 2025); NVIDIA (GR00T N1, 2025)
**Papers**: [pi0.5 arXiv:2504.16054](https://arxiv.org/abs/2504.16054), [GR00T N1 arXiv:2503.14734](https://arxiv.org/abs/2503.14734)
**Stage**: 9 | **Prereqs**: `25` | **Implement**: dual-system policy (slow reasoner, fast action head), heterogeneous co-training mixture

---

## 1. The Historical Breaking Point (What Broke Before This?)

pi0 and similar models work in the environments they were trained in. Open-world generalisation (a new home, new objects, long multi-step tasks like tidying a kitchen) needs more than imitation of one robot's data, and humanoids bring a large embodiment gap and very limited real data.

---

## 2. The Thought Experiment: "If I Were Inventing It"

- **Heterogeneous co-training**: use every source of knowledge at once (many robots, web captioning and VQA, high-level subtask labels, verbal instructions) so semantic understanding and low-level control improve together.
- **Hierarchy**: decide *what* to do slowly (reasoning, subtask prediction) and *how* to do it fast (continuous actions). Share one model or two coupled ones.
- **Data pyramid for humanoids**: web video and human data at the bottom, synthetic simulation data in the middle, real robot teleop on top.

---

## 3. Key Ideas (Step-by-Step)

### pi0.5
Builds on pi0. The model first predicts a **high-level semantic subtask** as text (for example "pick up the pillow"), then conditions the flow-matching action expert on it. Training mixes mobile manipulator data from many homes, other robot embodiments, web data, and human-annotated subtask labels. FAST-tokenised actions are used in the pretraining phase, flow matching actions in the post-training phase.

### GR00T N1
A **dual-system** humanoid model.
- System 2: a VLM (Eagle-2 based) that interprets the image and instruction at about 10 Hz.
- System 1: a **diffusion transformer** with flow matching that outputs motor action chunks at high rate, cross-attending to System 2 tokens.
- Trained end-to-end on a data pyramid: web and human video, synthetic data (simulation, neural-generated), and real humanoid teleoperation; latent actions are used to label video without actions.
- Embodiment-specific state and action encoders/decoders let one model serve different robots.

---

## 4. Tensor Contracts

```
System 2: images + text -> VLM tokens (B, N, D)     (slow, ~10 Hz)
System 1: noisy action chunk (B, H, a_dim) + state (B, s_dim) -> DiT with cross-attention to VLM tokens -> velocity (B, H, a_dim)
embodiment adapters: state_enc[e]: s_dim_e -> D, action_dec[e]: D -> a_dim_e
```

---

## 5. What You Implement Here

A dual-rate toy policy: a slow module that updates a latent "subtask" every $k$ steps and a fast flow-matching action head conditioned on it, with per-embodiment encoders and decoders, plus a dataset-mixture sampler with weights. Lab (`lab/`): flow action expert and FAST benchmark; measure how mixture weights change loss on each source.

---

## 6. Robot Connection

These are the current templates for generalist humanoid and mobile manipulation policies, and what the capstone fine-tune builds toward.

---

## 7. Downstream Unlocks

Capstone (`capstone/`): LoRA fine-tune a VLA on your own teleop data or a sim humanoid evaluation.

---

## 8. Self-Check Questions

1. What does a slow high-level text subtask give a fast low-level policy?
2. Why use different update rates for System 1 and System 2?
3. How do embodiment-specific encoders and decoders enable cross-robot training?
4. How would you weight a co-training mixture and detect negative transfer?
5. What do latent actions do for video data without action labels?

---

## Further Reading
- Physical Intelligence (2025). *pi0.5: a Vision-Language-Action Model with Open-World Generalization*.
- NVIDIA (2025). *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots*.
- Kahneman (2011). *Thinking, Fast and Slow* for the System 1/2 analogy.

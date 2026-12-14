# Paper 17: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA)

**Authors**: Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn (RSS 2023)
**Paper**: [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
**Stage**: 6 | **Prereqs**: `01`, `02` | **Implement**: action chunking transformer with a CVAE and temporal ensembling

---

## 1. The Historical Breaking Point (What Broke Before This?)

Fine manipulation (threading a zip tie, opening a cup lid) with cheap, imprecise hardware seemed to need expensive robots. Behavior cloning with one-step prediction suffers **compounding errors**: a small mistake moves the state off the demonstration distribution and errors snowball over hundreds of steps. Demonstrations are also noisy and multimodal.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. Predict a **chunk** of $k$ future actions at once. That divides the effective horizon by $k$, so there are fewer decisions to go wrong.
2. Handle the demonstrator's variability with a **latent style variable** $z$ (a conditional VAE), so the decoder is not forced to average modes.
3. At test time, query the policy every step and **average overlapping chunks** (temporal ensembling), which gives smooth motion and reacts to new observations.
4. Make teleoperation cheap and good: leader-follower arms with joint-space mapping (ALOHA).

---

## 3. Mathematical Derivation (Step-by-Step)

CVAE over action chunks $a_{t:t+k}$ given observation $o_t$:
$$\mathcal L = \underbrace{\|a_{t:t+k} - \hat a_{t:t+k}\|_1}_{\text{reconstruction}} + \beta\, D_{KL}\big(q_\phi(z\mid a_{t:t+k},\bar q_t)\,\|\,\mathcal N(0,I)\big)$$
- Encoder (training only): transformer over $[\text{CLS}; \text{joint pos}; a_{t:t+k}]$ gives $\mu,\sigma$ of $z$.
- Decoder: transformer decoder with $k$ learned query tokens; keys and values are image features from a ResNet, the joint state, and $z$.
- Test time: $z=0$.

Temporal ensembling: action executed at time $t$ is
$$a_t = \frac{\sum_i w_i\,\hat a_t^{(t-i)}}{\sum_i w_i},\quad w_i = e^{-m\,i}$$
combining predictions made at earlier steps for the current time. The paper uses $L_1$ loss and chunk size $k=100$.

---

## 4. Tensor Contracts

```
images: (B, n_cam, 3, H, W) -> ResNet18 -> tokens (B, n_cam * H'W', D)
qpos: (B, 14)   z: (B, 32)   queries: (k, D) learned
decoder out: (B, k, D) -> linear -> actions (B, k, 14)
encoder (train): (B, 1 + 1 + k, D) -> z: mu, logvar (B, 32)
```

---

## 5. What You Implement Here

`ActionChunkTransformer` with CVAE encoder and decoder, $L_1$ plus KL loss, and `TemporalEnsemble` buffer. Sanity test: overfit a single batch of chunks; check that the KL term is non-negative and that ensembling of identical predictions returns that prediction. Pairs with the teleop capture lab in `papers/18_umi/lab/`.

---

## 6. Robot Connection

The baseline imitation policy for LeRobot, with phone or webcam teleop data (your hardware) as the data source.

---

## 7. Downstream Unlocks

`18` UMI, `25` pi0 (chunked action expert), extras `E06` Robo-DM, `E07` D(R,O) Grasp, `E09` Fabrica.

---

## 8. Self-Check Questions

1. Show how chunking reduces the effective horizon and compounding error.
2. Why add a CVAE and why drop the encoder at test time?
3. Why $L_1$ instead of $L_2$?
4. What does temporal ensembling cost in latency and what does it give?
5. How would diffusion (`07`) replace the CVAE here?

---

## Further Reading
- Zhao et al. (2023). *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*.
- Fu et al. (2024). *Mobile ALOHA*.
- Hugging Face LeRobot documentation.

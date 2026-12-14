# Paper 25: pi0 (Flow-Matching VLA) and FAST Action Tokenization

**Authors**: Black et al., Physical Intelligence (pi0, 2024); Pertsch et al. (FAST, 2025)
**Papers**: [pi0 arXiv:2410.24164](https://arxiv.org/abs/2410.24164), [FAST arXiv:2501.09747](https://arxiv.org/abs/2501.09747)
**Stage**: 9 | **Prereqs**: `06`, `24` | **Implement**: flow-matching action expert, blockwise attention mask, DCT action compression

---

## 1. The Historical Breaking Point (What Broke Before This?)

Autoregressive VLAs (RT-2, OpenVLA) emit coarse, binned actions one token at a time, which limits control frequency and fine dexterity. Diffusion heads are continuous and chunked but earlier ones did not inherit the VLM's knowledge. High-frequency dexterous tasks (folding laundry at 50 Hz) need both.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Keep the VLM for perception and language. Add a **separate smaller transformer, the action expert**, that attends to the VLM's key-value states and generates a continuous **action chunk with flow matching** (paper `06`). Do a handful of integration steps per chunk. For the autoregressive path, compress actions before tokenising so a chunk needs far fewer tokens (FAST).

---

## 3. Key Ideas (Step-by-Step)

### pi0
- Backbone: PaliGemma 3B (SigLIP + Gemma). Action expert: about 300M parameters, sharing attention with the VLM tokens (mixture-of-experts style, separate weights per stream).
- Blockwise causal attention: image and language tokens attend to each other; proprioceptive state token attends to the prefix; action tokens attend to everything before, and to each other bidirectionally.
- Flow matching on the action chunk, as in paper `06`, with noise at one end of the time axis and the clean action at the other. The open-source `openpi` code puts noise at $\tau=1$ and integrates down to 0 with about 10 Euler steps, so check the time direction before copying formulas. The loss is the squared error to the velocity (noise minus action), and training samples $\tau$ from a beta distribution that emphasises noisier times. Chunks are 50 actions at up to 50 Hz.

### FAST
Compress action chunks with a **discrete cosine transform** per dimension (energy concentrates in low frequencies), quantise coefficients, flatten, and apply **byte-pair encoding**. Result: roughly 5x to 10x fewer tokens than naive per-step binning at similar fidelity, which makes autoregressive VLA training on high-frequency data practical.

---

## 4. Tensor Contracts

```
prefix tokens (images + text): (B, N_p, D)   state token: (B, 1, D)
noisy action chunk: (B, H, a_dim)  H = 50   tau: (B,)
action expert -> velocity: (B, H, a_dim)
FAST: chunk (H, a_dim) -> DCT (H, a_dim) -> quantise -> flatten -> BPE -> tokens (n_tok,)
```

---

## 5. What You Implement Here

`ActionExpert` (small transformer with blockwise mask over [prefix; state; actions]), pi0-style `flow_loss` with the beta time sampler, an Euler sampler, and `fast_encode` / `fast_decode` (DCT plus quantisation; BPE optional). Lab (`26_pi05_groot/lab/`): flow action expert on toy data and a FAST compression benchmark (tokens per chunk vs reconstruction error).

---

## 6. Robot Connection

The strongest open recipe for dexterous manipulation today and the one you will most likely fine-tune with LoRA (via `openpi` or LeRobot) in the capstone.

---

## 7. Downstream Unlocks

`26` pi0.5 and GR00T N1, capstone VLA fine-tune.

---

## 8. Self-Check Questions

1. Why separate action-expert weights from the VLM weights?
2. Draw the blockwise attention mask for prefix, state and action blocks.
3. Why sample flow time from a beta distribution that favours noisy times?
4. Why does DCT before tokenisation help compression?
5. Latency budget: how many network calls per chunk and what control rate results?

---

## Further Reading
- Black et al. (2024). *pi0: A Vision-Language-Action Flow Model for General Robot Control*.
- Pertsch et al. (2025). *FAST: Efficient Action Tokenization for Vision-Language-Action Models*.
- Physical Intelligence `openpi` repository.

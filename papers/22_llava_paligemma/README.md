# Paper 22: LLaVA and PaliGemma: Connecting Vision Encoders to Language Models

**Authors**: Liu, Li, Wu, Lee (LLaVA, NeurIPS 2023); Beyer et al. (PaliGemma, 2024)
**Papers**: [LLaVA arXiv:2304.08485](https://arxiv.org/abs/2304.08485), [PaliGemma arXiv:2407.07726](https://arxiv.org/abs/2407.07726)
**Stage**: 8 | **Prereqs**: `03`, `21` | **Implement**: vision-to-LLM projector, prefix attention mask, LoRA fine-tune

---

## 1. The Historical Breaking Point (What Broke Before This?)

CLIP aligns images and short texts but cannot answer questions, follow instructions or reason. Language models can reason but cannot see. Training a multimodal model from scratch is far too expensive.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Reuse two strong pretrained parts and train only the **glue**: a vision encoder (CLIP or SigLIP) produces patch features, a small **projector** maps them into the language model's token embedding space, and the LLM treats them as extra "words" in the prompt. Then instruction-tune on image-conversation data.

---

## 3. Key Ideas (Step-by-Step)

### LLaVA
1. Image $\to$ ViT patch features $Z_v\in\mathbb R^{N\times D_v}$.
2. Projector $H_v = W Z_v$ (linear in v1, a 2-layer MLP in v1.5), $H_v\in\mathbb R^{N\times D_{\text{llm}}}$.
3. Sequence: $[\text{image tokens}; \text{text tokens}]$ into the LLM; loss only on answer tokens.
4. Stage 1: train only the projector for feature alignment on caption data. Stage 2: fine-tune projector and LLM on visual instruction data (often with LoRA, paper `03`).

### PaliGemma
SigLIP-So400m vision encoder + Gemma 2B language model. Image tokens and the prompt form a **prefix** with **full (bidirectional) attention**; the generated answer uses causal attention. Pretrained on a broad multitask mixture (captioning, VQA, detection, segmentation as text), then transferred. Image tokens come first, so the answer can attend to all of them.

Attention mask for prefix-LM:
$$M_{ij}=\begin{cases}1 & j\le P \text{ (prefix, any query)}\\ 1 & P<j\le i\\ 0 & \text{otherwise}\end{cases}$$

---

## 4. Tensor Contracts

```
image: (B, 3, H, W) -> vision encoder -> (B, N, D_v)
projector: (B, N, D_v) -> (B, N, D_llm)
text embeddings: (B, L, D_llm)
sequence: (B, N + L, D_llm)    mask: (N + L, N + L) prefix-bidirectional, rest causal
logits: (B, N + L, vocab); loss on answer positions only
```

---

## 5. What You Implement Here

`Projector` (linear and MLP), `prefix_lm_mask`, and a LoRA-wrapped toy language model that answers questions about synthetic shapes. Sanity test: with the mask, image tokens may see each other and the future answer tokens may not be seen by earlier positions. Lab (`lab/`): spatial grounding probe, ask "which object is to the left of the red cube" on rendered MuJoCo scenes.

---

## 6. Robot Connection

PaliGemma is the backbone of pi0 and pi0.5, and Llama-based VLMs are the backbone of OpenVLA. A VLA is a VLM whose outputs are actions.

---

## 7. Downstream Unlocks

`23` RT-2, `24` OpenVLA, `25` pi0, `26` pi0.5 and GR00T N1.

---

## 8. Self-Check Questions

1. Why train only the projector first?
2. How many tokens does an image add and how does that affect latency?
3. What is the difference between a causal mask and a prefix-LM mask?
4. Why mask the loss on the image and prompt tokens?
5. What spatial information can a frozen CLIP-style encoder not provide?

---

## Further Reading
- Liu et al. (2023). *Visual Instruction Tuning* and Liu et al. (2024) *Improved Baselines with Visual Instruction Tuning*.
- Beyer et al. (2024). *PaliGemma: A versatile 3B VLM for transfer*.
- Hu et al. (2022). *LoRA* (paper `03`).

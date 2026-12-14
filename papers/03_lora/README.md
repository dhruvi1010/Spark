# Paper 03: LoRA: Low-Rank Adaptation of Large Language Models

**Authors**: Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen (ICLR 2022)
**Paper**: [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
**Stage**: 1 | **Prereqs**: `01` | **Implement**: `LoRALinear`, `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Full fine-tuning updates every weight. For a 7B-parameter VLA in fp32 with Adam, you store weights, gradients and two optimizer moments: roughly $4 \times 4 \times 7\text{B}$ bytes $\approx 112$ GB. One consumer GPU cannot do it, and every task needs its own full copy of the model.

Earlier fixes had costs:
- **Adapters** add extra layers in series, which adds inference latency.
- **Prefix / prompt tuning** eats into the context window and is hard to optimise.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. Pretrained weights already encode most of what we need. The *change* needed for a new task is probably simple.
2. Hypothesis: the update $\Delta W$ has **low intrinsic rank**.
3. So do not learn $\Delta W \in \mathbb{R}^{d\times k}$ directly. Learn two thin matrices $B \in \mathbb{R}^{d\times r}$ and $A \in \mathbb{R}^{r\times k}$ with $r \ll \min(d,k)$, and set $\Delta W = BA$.
4. Initialise $B = 0$ so the model starts **exactly** at the pretrained function.
5. After training, merge $W \leftarrow W + BA$: zero extra inference cost.

---

## 3. Mathematical Derivation (Step-by-Step)

Frozen base $W_0 \in \mathbb{R}^{d_{out}\times d_{in}}$:
$$h = W_0 x + \frac{\alpha}{r} B A x$$

- $A \sim$ Kaiming uniform, $B = 0$, so $\Delta W = 0$ at step 0.
- $\alpha / r$ scaling keeps the effective learning rate roughly stable when you change $r$.

**Parameter count**: full $d_{out} d_{in}$ vs LoRA $r(d_{in} + d_{out})$. For $d_{in} = d_{out} = 4096$, $r = 16$: $16.8\text{M}$ vs $131\text{k}$, about $128\times$ fewer.

**Gradients**: only $A$ and $B$ receive gradients. With $g = \partial L / \partial h$:
$$\frac{\partial L}{\partial B} = \frac{\alpha}{r}\, g\,(Ax)^\top,\qquad \frac{\partial L}{\partial A} = \frac{\alpha}{r}\, B^\top g\, x^\top$$
Note that at step 0, $\partial L/\partial A = 0$ because $B = 0$; $B$ moves first, then $A$ starts learning.

**Merge**: $W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$.

---

## 4. Tensor Contracts & Architecture

```
x: (B, T, d_in)
  ├── base: frozen Linear(d_in, d_out) ───────────────┐
  └── x @ A^T: (B, T, r) -> @ B^T: (B, T, d_out) * α/r ┤
                                                      + -> (B, T, d_out)
A: (r, d_in)   trainable, Kaiming init
B: (d_out, r)  trainable, zeros init
```

---

## 5. What You Implement Here

- `LoRALinear`: frozen `base`, trainable `lora_A`, `lora_B`, scaling $\alpha/r$.
- `Model`: two `LoRALinear` layers with GELU.

Tests check that `base` gets **no** gradient (`audit_gradients(..., expected_frozen_names=["base"])`). `train_sanity.py` overfits a target made from the same frozen base plus a different low-rank update, which LoRA can reach exactly.

---

## 6. Robot Connection

- OpenVLA and pi0 fine-tunes on a single RTX 4090 are LoRA fine-tunes.
- One base VLA plus many small LoRA files gives one adapter per robot, task or site.

---

## 7. Downstream Unlocks

`22` LLaVA / PaliGemma fine-tuning, `24` OpenVLA, `25-26` pi0 family, capstone fine-tune.

---

## 8. Self-Check Questions

1. Why initialise $B = 0$ and not $A = 0$? What would go wrong with both zero?
2. Compute LoRA parameters for $d=4096$, $r=8$ on $W_Q, W_V$ in 32 layers.
3. Why does LoRA add no latency after merging, unlike adapters?
4. What does the $\alpha/r$ factor buy you when sweeping $r$?
5. Which layers would you put LoRA on in a VLA, and why?

---

## Further Reading
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*.
- Aghajanyan et al. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*.

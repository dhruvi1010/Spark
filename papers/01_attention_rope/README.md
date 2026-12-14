# Paper 01: Attention Is All You Need + RoFormer (RoPE)

**Authors**: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin (NeurIPS 2017); Su, Lu, Pan, Murtadha, Wen, Liu (2021)
**Papers**: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762), [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
**Stage**: 1 | **Prereqs**: none | **Implement**: `RotaryEmbedding`, `CausalSelfAttention`, `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Before 2017, sequences were modelled with RNNs and LSTMs:
$$h_t = f(h_{t-1}, x_t)$$

1. **Sequential bottleneck**: $h_t$ needs $h_{t-1}$, so a sequence of length $T$ takes $O(T)$ serial steps. GPUs sit idle.
2. **Long-range decay**: information from token 1 must survive $T$ nonlinear updates to reach token $T$. Gradients vanish or explode along that path.
3. **Fixed-size memory**: the whole past is squeezed into one vector $h_t$.

Bahdanau attention (2014) patched point 3 by letting the decoder look back at all encoder states, but the RNN was still there.

Absolute position embeddings (sinusoidal or learned) then became the standard way to tell a Transformer *where* a token is. They add position to the content vector, so attention scores mix "what" and "where" and do not depend only on the **relative** offset $m - n$. That hurts extrapolation to longer sequences.

---

## 2. The Thought Experiment: "If I Were Inventing It"

1. **Drop recurrence.** Let every token look directly at every other token in one step. Path length between any two tokens becomes $O(1)$ and all positions compute in parallel.
2. **Make lookup soft and learnable.** Each token emits a *query* ("what am I looking for"), a *key* ("what do I contain") and a *value* ("what I give if chosen"). The match score is a dot product $q \cdot k$, turned into weights with a softmax.
3. **Several heads.** One softmax can only focus on one pattern. Split $D$ into $H$ heads so the layer attends to several things at once.
4. **Position as rotation (RoPE).** If I rotate $q$ by angle $m\theta$ and $k$ by $n\theta$, their dot product depends only on $(m-n)\theta$. Relative position falls out for free, without touching the values.
5. **Causality for control.** A policy or dynamics model must not see the future, so mask out $j > i$.

---

## 3. Mathematical Derivation (Step-by-Step)

### 3.1 Scaled dot-product attention
$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad \text{Attn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V$$

**Why $\sqrt{d_h}$?** If $q, k$ have i.i.d. entries with mean 0 and variance 1, then $q \cdot k = \sum_{i=1}^{d_h} q_i k_i$ has variance $d_h$. Large logits saturate the softmax and kill gradients. Dividing by $\sqrt{d_h}$ restores unit variance.

**Causal mask**: $M_{ij} = 0$ if $j \le i$, else $-\infty$.

### 3.2 Multi-head attention
$$\text{head}_h = \text{Attn}(QW^h_Q, KW^h_K, VW^h_V),\qquad \text{MHA}(X) = [\text{head}_1;\dots;\text{head}_H]\,W_O$$
with $d_h = D/H$, so total cost equals one full-width head.

### 3.3 The block (pre-norm, as in modern code)
$$X' = X + \text{MHA}(\text{LN}(X)),\qquad X'' = X' + \text{FFN}(\text{LN}(X'))$$

### 3.4 RoPE
Split each head vector into 2D pairs $(x_{2i}, x_{2i+1})$ and rotate pair $i$ by angle $m\theta_i$ at position $m$:
$$\theta_i = \text{base}^{-2i/d_h},\qquad \begin{pmatrix} x'_{2i} \\ x'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix} x_{2i} \\ x_{2i+1}\end{pmatrix}$$

Because rotation matrices satisfy $R_m^\top R_n = R_{n-m}$:
$$\langle R_m q, R_n k\rangle = q^\top R_{n-m}\, k$$
The score depends only on the relative offset. RoPE is applied to $q$ and $k$ only, never to $v$.

---

## 4. Tensor Contracts & Architecture

```
x: (B, T, D)
  -> LayerNorm
  -> qkv Linear: (B, T, 3D) -> chunk -> q, k, v: (B, T, D)
  -> view + transpose: (B, H, T, d_h)          d_h = D / H
  -> RoPE(q, k): (B, H, T, d_h)                 cos/sin buffers: (1, 1, T_max, d_h/2)
  -> scores = q @ k^T / sqrt(d_h): (B, H, T, T)
  -> masked_fill(upper triangle, -inf) -> softmax over last dim
  -> attn @ v: (B, H, T, d_h) -> transpose + reshape: (B, T, D)
  -> out Linear: (B, T, D) -> + residual
  -> LayerNorm -> FFN (D -> 4D -> D) -> + residual
out: (B, T, D)
```

---

## 5. What You Implement Here

- `RotaryEmbedding`: precompute `inv_freq`, `cos`, `sin` buffers; rotate even/odd pairs of `q` and `k`.
- `CausalSelfAttention`: fused `qkv` projection, head split, RoPE, causal mask, softmax, merge heads.
- `Model`: stack of pre-norm blocks, output `(B, T, D)`.

Tests check shapes, gradient flow, and **causality** (changing token $t=9$ must not change output at $t=0$). `train_sanity.py` overfits one batch.

---

## 6. Robot Connection

- Every policy that reads a history of observations (RMA adaptation module, humanoid next-token control, ACT, VLAs) is a causal sequence model.
- RoPE lets a policy trained on short horizons generalise better to longer ones, and is the position scheme inside the Gemma and Llama backbones used by PaliGemma, OpenVLA and pi0.
- Sim test in `papers/02_vit/sim/` trains this block as a MuJoCo dynamics predictor.

---

## 7. Downstream Unlocks

`02` ViT, `03` LoRA, `07` Diffusion Policy (transformer denoiser), `15` humanoid next-token prediction, `17` ACT, `21-26` VLMs and VLAs.

---

## 8. Self-Check Questions

1. Show why $\text{Var}(q\cdot k) = d_h$ under unit-variance assumptions.
2. Why is the mask added before the softmax and not applied after?
3. Prove $\langle R_m q, R_n k\rangle$ depends only on $n - m$.
4. Why is RoPE applied to $q$ and $k$ but not $v$?
5. What is the time and memory cost of attention in $T$, and why does it matter for long robot trajectories?

---

## Further Reading
- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS.
- Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Bahdanau et al. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*.

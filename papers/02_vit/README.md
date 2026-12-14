# Paper 02: An Image is Worth 16x16 Words (Vision Transformer, ViT)

**Authors**: Dosovitskiy, Beyer, Kolesnikov, Weissenborn, Zhai, Unterthiner, Dehghani, Minderer, Heigold, Gelly, Uszkoreit, Houlsby (ICLR 2021)
**Paper**: [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
**Stage**: 1 | **Prereqs**: `01` | **Implement**: `PatchEmbed`, `Model` in `model.py`

---

## 1. The Historical Breaking Point (What Broke Before This?)

Vision was dominated by CNNs. Their inductive biases (locality, weight sharing, translation equivariance) are great with little data, but:

1. **Receptive field grows slowly.** Relating two far-apart pixels needs many stacked layers.
2. **Separate architectures.** Language moved to Transformers that scaled smoothly with data and compute; vision could not reuse that tooling.
3. Earlier "attention for images" work applied attention per pixel or in local windows, which was expensive and hard to scale.

---

## 2. The Thought Experiment: "If I Were Inventing It"

A Transformer eats a sequence of vectors. So turn an image into one:

1. Cut the image into $P \times P$ patches. A $224 \times 224$ image with $P = 16$ gives $14 \times 14 = 196$ "words".
2. Flatten each patch and project it linearly to $D$ dims. That is exactly a convolution with kernel = stride = $P$.
3. Add learned position embeddings so the model knows where each patch came from.
4. Run a standard Transformer encoder (no causal mask, every patch sees every patch).
5. For classification, read out a `[CLS]` token or average the patch tokens.

The bet: with enough data, learned global attention beats hand-designed convolution biases.

---

## 3. Mathematical Derivation (Step-by-Step)

Image $x \in \mathbb{R}^{H\times W\times C}$, patch size $P$, number of patches $N = HW/P^2$.

$$x_p \in \mathbb{R}^{N \times (P^2 C)},\qquad z_0 = [x_{\text{cls}};\ x_p^1 E;\ \dots;\ x_p^N E] + E_{\text{pos}},\quad E \in \mathbb{R}^{(P^2C)\times D}$$

For $\ell = 1..L$ (pre-norm):
$$z'_\ell = z_{\ell-1} + \text{MSA}(\text{LN}(z_{\ell-1})),\qquad z_\ell = z'_\ell + \text{MLP}(\text{LN}(z'_\ell))$$
$$y = \text{LN}(z_L^0)\quad\text{(CLS readout)}$$

**Cost**: attention is $O(N^2 D)$. Halving $P$ multiplies $N$ by 4 and attention cost by 16. This is why robot policies use small images (for example $224$ with $P=14$ or $16$) and why token count is the main latency knob in VLAs.

---

## 4. Tensor Contracts & Architecture

```
x: (B, C, H, W)
  -> Conv2d(C, D, kernel=P, stride=P): (B, D, H/P, W/P)
  -> flatten(2).transpose(1, 2): (B, N, D)          N = (H/P) * (W/P)
  -> + pos_embed (1, N, D)
  -> TransformerEncoder x L (pre-norm, GELU MLP 4D)
  -> LayerNorm
out: (B, N, D)   patch tokens (this repo keeps all tokens, no CLS)
```

---

## 5. What You Implement Here

- `PatchEmbed`: patchify with one `Conv2d`, return `(B, N, D)`.
- `Model`: patch embed + learned positional embedding + encoder + final LayerNorm.

Tests check `(2, 3, 32, 32) -> (2, 16, 32)` for $P = 8$.

**Sim test** (`sim/`): render MuJoCo pendulum frames, push them through your ViT, and check that the embeddings track the pendulum angle. It also trains paper `01` as a dynamics model on MuJoCo rollouts.

---

## 6. Robot Connection

- Patch tokens are the visual input of almost every modern robot policy: ACT uses a CNN backbone, but Octo, OpenVLA, pi0 and GR00T use ViT-style encoders (often SigLIP or DINOv2).
- Number of patches sets inference latency; at 50 Hz control this matters.

---

## 7. Downstream Unlocks

`17` ACT, `19` scene representations, `21` CLIP / SigLIP (ViT image tower), `22-26` VLMs and VLAs.

---

## 8. Self-Check Questions

1. Why is patch embedding equivalent to a strided convolution?
2. How many tokens does a $224\times224$ image make with $P=14$? With $P=16$?
3. What inductive biases does ViT give up compared with a CNN, and what does it need instead?
4. What happens to learned position embeddings if you change image resolution at test time?
5. CLS token vs mean pooling: when would a robot policy prefer keeping all patch tokens?

---

## Further Reading
- Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR.
- Oquab et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*.

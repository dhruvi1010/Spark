# Paper 21: CLIP and SigLIP: Contrastive Vision-Language Pretraining

**Authors**: Radford et al. (ICML 2021); Zhai, Mustafa, Kolesnikov, Beyer (ICCV 2023)
**Papers**: [CLIP arXiv:2103.00020](https://arxiv.org/abs/2103.00020), [SigLIP arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
**Stage**: 8 | **Prereqs**: `02` | **Implement**: dual encoder, InfoNCE loss, sigmoid loss

---

## 1. The Historical Breaking Point (What Broke Before This?)

Vision models were trained for a fixed label set (ImageNet's 1000 classes) and could not recognise new categories without new labelled data. Text supervision on the web is abundant but noisy and does not come as class labels.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Predicting the exact caption of an image is hard. Predicting **which caption goes with which image in a batch** is easy and teaches the same alignment. Train an image encoder and a text encoder so that matching pairs are close in a shared space and mismatched pairs are far. Then classification is "which text prompt is closest to this image".

---

## 3. Mathematical Derivation (Step-by-Step)

Normalised embeddings $u_i = f_{\text{img}}(x_i)/\|\cdot\|$, $v_j = f_{\text{txt}}(y_j)/\|\cdot\|$, similarity $s_{ij}=\tau\,u_i^\top v_j$ with learnable temperature.

**CLIP (softmax InfoNCE, symmetric)**:
$$\mathcal L=-\frac1{2B}\sum_i\Big[\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}}+\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ji}}}\Big]$$
Needs the whole batch similarity matrix for the normaliser, which complicates large-batch distributed training.

**SigLIP (pairwise sigmoid)**: treat each pair as an independent binary problem with label $z_{ij}=1$ if $i=j$ else $-1$:
$$\mathcal L=-\frac1B\sum_{i}\sum_{j}\log\sigma\big(z_{ij}(s_{ij}+b)\big)$$
with learnable bias $b$. No global normalisation, works well at small and large batch sizes, and is cheap to shard. SigLIP image towers are what PaliGemma, OpenVLA and pi0 use.

Zero-shot classification: embed prompts "a photo of a {class}", pick the argmax similarity.

---

## 4. Tensor Contracts

```
images: (B, 3, H, W) -> ViT -> pooled (B, D) -> proj -> u: (B, E), L2-normalised
text: (B, L) token ids -> text transformer -> (B, D) -> proj -> v: (B, E)
logits: (B, B) = exp(t) * u @ v^T     labels: arange(B)  (CLIP)   or  +1 diag / -1 off-diag (SigLIP)
```

---

## 5. What You Implement Here

`DualEncoder` (reusing the ViT from `02` and a small text transformer from `01`), `clip_loss`, `siglip_loss`, zero-shot classifier. Sanity test: single-batch overfit drives the diagonal similarity above off-diagonal for all pairs. Sim test: a small synthetic shapes-and-colours dataset.

---

## 6. Robot Connection

Language-conditioned robotics starts here: F3RM (extra `E04`) distils CLIP features into 3D, and SigLIP is the vision tower in most open VLAs.

---

## 7. Downstream Unlocks

`22` LLaVA / PaliGemma, `23` RT-2, `24` OpenVLA, extra `E04`.

---

## 8. Self-Check Questions

1. Why is predicting the pairing easier than generating the caption?
2. What is the role of the temperature and what happens if it is too high?
3. Why does the sigmoid loss need a bias term?
4. How does batch size affect each loss?
5. What does a frozen CLIP embedding lack for fine-grained manipulation?

---

## Further Reading
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*.
- Zhai et al. (2023). *Sigmoid Loss for Language Image Pre-Training*.
- Oord et al. (2018). *Representation Learning with Contrastive Predictive Coding* (InfoNCE).

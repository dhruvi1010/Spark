# Paper 23: RT-1 and RT-2: Robotics Transformers and Web-to-Action Transfer

**Authors**: Brohan et al. (RT-1, RSS 2023); Brohan et al. (RT-2, CoRL 2023)
**Papers**: [RT-1 arXiv:2212.06817](https://arxiv.org/abs/2212.06817), [RT-2 arXiv:2307.15818](https://arxiv.org/abs/2307.15818)
**Stage**: 9 | **Prereqs**: `22` | **Implement**: action tokenisation (binning), image-language-to-action transformer

---

## 1. The Historical Breaking Point (What Broke Before This?)

Robot policies were trained per task on small datasets and did not generalise to new objects, instructions or scenes. Web-scale vision-language models knew a huge amount about objects and concepts but could not output robot actions.

---

## 2. The Thought Experiment: "If I Were Inventing It"

- **RT-1**: robotics should follow the Transformer recipe too. Collect a large, diverse real-robot dataset (about 130k episodes, 700+ tasks), tokenise images and instructions, and **discretise actions into bins** so control becomes a classification problem the Transformer is good at.
- **RT-2**: if actions are just tokens, a pretrained VLM can **emit them as text**. Co-fine-tune on web VQA and robot data so web knowledge transfers (put the banana next to the number that is the sum of 2+1).

---

## 3. Key Ideas (Step-by-Step)

### RT-1
- EfficientNet image encoder conditioned on the language instruction with FiLM layers, TokenLearner to compress to 8 tokens per image, a causal Transformer over the history of image tokens, then a head per action dimension.
- Action: 7 arm dims + 3 base dims + mode, each discretised into **256 bins**. Runs at about 3 Hz.

### RT-2
- Actions encoded as text tokens, for example "1 128 91 241 5 101 127 217".
- VLM backbones (PaLI-X, PaLM-E); co-fine-tuned on VQA and robot trajectories so the model keeps its web knowledge. At inference, constrain output vocabulary to action tokens.

Discretisation: $b = \text{round}\big(255\cdot\frac{a-a_{\min}}{a_{\max}-a_{\min}}\big)$ per dimension; decode by the bin centre.

---

## 4. Tensor Contracts

```
images: (B, T_h, 3, H, W) -> encoder + FiLM(instr) -> (B, T_h, N_tok, D)
transformer -> (B, D)
action logits: (B, n_dims, 256)    loss: CE per dimension
```

---

## 5. What You Implement Here

`ActionTokenizer` (bin, unbin, clipping to range, round-trip error bound), RT-1 style `Policy` with FiLM and TokenLearner-lite, and cross-entropy training. Sanity test: bin and unbin error is at most half a bin width; single-batch overfit. Lab (`24_octo_openvla/lab/`) uses the same tokenizer.

---

## 6. Robot Connection

Establishes the "actions are tokens" recipe used by OpenVLA and the foil that pi0 and FAST improve on.

---

## 7. Downstream Unlocks

`24` Octo and OpenVLA, `25` pi0 and FAST, extra `E01` Open X-Embodiment.

---

## 8. Self-Check Questions

1. What are the information losses from 256-bin discretisation, and which tasks suffer?
2. Why co-fine-tune on web data instead of only robot data?
3. What limits the control rate of a large autoregressive VLA?
4. How does FiLM condition a vision encoder on language?
5. How would you evaluate generalisation to unseen objects fairly?

---

## Further Reading
- Brohan et al. (2022). *RT-1: Robotics Transformer for Real-World Control at Scale*.
- Brohan et al. (2023). *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*.
- Perez et al. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer*.

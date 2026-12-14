# Paper 24: Octo and OpenVLA: Open-Source Generalist Robot Policies

**Authors**: Octo Model Team (2024); Kim et al. (OpenVLA, 2024)
**Papers**: [Octo arXiv:2405.12213](https://arxiv.org/abs/2405.12213), [OpenVLA arXiv:2406.09246](https://arxiv.org/abs/2406.09246)
**Stage**: 9 | **Prereqs**: `03`, `23` | **Implement**: action binning tokenizer, OpenVLA style inference probe, LoRA fine-tune

---

## 1. The Historical Breaking Point (What Broke Before This?)

RT-1 and RT-2 were closed. There was no open, fine-tunable generalist policy that practitioners could adapt to their own robot and sensors, and there was a large public dataset (Open X-Embodiment) that few models used well.

---

## 2. The Thought Experiment: "If I Were Inventing It"

- **Octo**: a flexible transformer policy pretrained on 800k Open X-Embodiment trajectories. Make inputs and outputs modular (different cameras, language or goal images) with new heads you can add at fine-tuning time. Use a diffusion head for continuous actions.
- **OpenVLA**: take a strong open VLM and fine-tune it to emit action tokens, using the same RT-2 idea but with open weights and parameter-efficient fine-tuning.

---

## 3. Key Ideas (Step-by-Step)

### Octo
Tokenise language, images (patches) and **readout tokens**; a block-wise causal Transformer processes them; a small diffusion action head decodes readout tokens into action chunks. Pretrained models of 27M and 93M parameters. Fine-tune in hours on a single GPU.

### OpenVLA (7B)
- Vision: fused DINOv2 and SigLIP features; projector; Llama 2 7B language model.
- Actions: each dimension discretised to 256 bins, mapped onto the **256 least used tokens** in the Llama vocabulary; predicted autoregressively.
- Data: about 970k real episodes from Open X-Embodiment.
- Fine-tuning: full or **LoRA** (paper `03`) on a single consumer GPU; 4-bit quantisation for inference.
- Control rate is low (a few Hz on a 4090), a key limitation that FAST and flow-matching action experts address.

Action to token: $\text{token} = V - 1 - b$ for bin $b\in[0,255]$ (reusing the tail of the vocabulary); decode inverts the mapping.

---

## 4. Tensor Contracts

```
OpenVLA: image (B, 3, 224, 224) -> fused encoder -> (B, 256, D_v) -> projector -> (B, 256, 4096)
prompt "What action should the robot take to {instruction}?" -> embeddings (B, L, 4096)
Llama -> next-token logits (B, ., V); take 7 action-dim tokens -> bins -> continuous action (B, 7)
```

---

## 5. What You Implement Here

`ActionBinTokenizer` with the vocabulary-tail mapping, a toy VLA (small transformer) that emits action tokens, and a LoRA fine-tune loop. Lab (`lab/`): action binning round-trip test and an OpenVLA inference probe if you have the weights on the 4090 (otherwise run a tiny stand-in). Report latency per action and token accuracy.

---

## 6. Robot Connection

The reference open-source starting point for language-conditioned manipulation on your own robot or sim, via LeRobot or the OpenVLA repository.

---

## 7. Downstream Unlocks

`25` pi0 and FAST, `26` pi0.5 and GR00T, capstone VLA fine-tune.

---

## 8. Self-Check Questions

1. Why map action bins to the least-used tokens?
2. What is the cost of autoregressive action decoding per control step?
3. Why does Octo use a diffusion head, and how does that change latency?
4. How does LoRA make 7B fine-tuning possible on one GPU?
5. What does Open X-Embodiment change about generalisation across robots?

---

## Further Reading
- Octo Model Team (2024). *Octo: An Open-Source Generalist Robot Policy*.
- Kim et al. (2024). *OpenVLA: An Open-Source Vision-Language-Action Model*.
- Open X-Embodiment Collaboration (2023). *Open X-Embodiment: Robotic Learning Datasets and RT-X Models*.

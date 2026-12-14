# Spark

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> **Robot learning from fundamentals to the newest models, from scratch in PyTorch**: Transformers, Diffusion and Flow Matching, RL and locomotion Sim2Real, Teleoperation, Real2Sim2Real, VLMs, VLAs and robot foundation models. Papers are ordered by prerequisites, with no forward references.

---

## Philosophy and Vision

Most paper implementations are isolated repos with different interfaces and hidden assumptions. Spark builds one connected library, so each paper reuses what you already built:

* **Strict topological order:** paper 07 (Diffusion Policy) builds on 01 (attention), 05 (DDIM) and 06 (Flow Matching). Paper 25 (pi0) builds on 06 and 24.
* **Zero magic:** no high-level wrappers hiding the math. Every layer, loss and update step is written out and tested.
* **Understand, then implement, then simulate:** read the breakdown, code it, then test it in MuJoCo, MJ Lab or Isaac Lab where it makes sense.

---

## The Paper-to-PyTorch Pipeline

```
[1. Paper breakdown] --> [2. Tensor shape contract] --> [3. Bottom-up coding]
                                                                  |
[6. Sim test / lab] <-- [5. One-batch overfit gate] <-- [4. Gradient audit]
```

1. **Breakdown (`README.md` per paper):** the breaking point, the "if I were inventing it" thought experiment, step-by-step math, tensor contracts, robot connection, downstream unlocks, self-check questions.
2. **Shape contract (`model.py`):** every transformation has an explicit dimension trace.
3. **Bottom-up coding:** leaf blocks first, with `# TODO` regions for you. A reference `solution.py` sits beside it for when you are stuck.
4. **Gradient audit:** no NaN or Inf, frozen and target networks get no gradient.
5. **One-batch overfit gate (`train_sanity.py`):** a small model must drive loss to near zero on one batch before you scale.
6. **Sim test or lab (`sim/` or `lab/` inside the paper):** MuJoCo, MJ Lab, Isaac Lab, teleop and real2sim runs.

---

## Roadmap (26 papers in 9 stages)

<details open>
<summary><b>Stage 1: Transformers & Adaptation (#01 to #03)</b></summary>

- **#01 Attention Is All You Need + RoPE** (Vaswani et al., 2017; Su et al., 2021)
- **#02 An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)** (Dosovitskiy et al., 2020)
- **#03 LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021)
</details>

<details>
<summary><b>Stage 2: Diffusion & Flow Matching (#04 to #07)</b></summary>

- **#04 Denoising Diffusion Probabilistic Models (DDPM)** (Ho et al., 2020)
- **#05 DDIM & Classifier-Free Diffusion Guidance** (Song et al., 2020; Ho & Salimans, 2022)
- **#06 Flow Matching for Generative Modeling** (Lipman et al., 2022)
- **#07 Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** (Chi et al., 2023)
</details>

<details>
<summary><b>Stage 3: RL for Continuous Control (#08 to #09)</b></summary>

- **#08 Proximal Policy Optimization (PPO) + GAE** (Schulman et al., 2017)
- **#09 Soft Actor-Critic (SAC)** (Haarnoja et al., 2018)
</details>

<details>
<summary><b>Stage 4: Quadruped Locomotion & Sim2Real (#10 to #14)</b></summary>

- **#10 Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning** (Rudin et al., 2021)
- **#11 Domain Randomization & Actuator Modeling** (Tobin et al., 2017; Hwangbo et al., 2019)
- **#12 RMA: Rapid Motor Adaptation for Legged Robots** (Kumar et al., 2021)
- **#13 Teacher-Student & Perceptive Quadruped Locomotion** (Lee et al., 2020; Miki et al., 2022)
- **#14 AMP: Adversarial Motion Priors for Stylized Physics-Based Control** (Peng et al., 2021)
</details>

<details>
<summary><b>Stage 5: Humanoid Locomotion (#15 to #16)</b></summary>

- **#15 Humanoid Locomotion as Next Token Prediction** (Radosavovic et al., 2024)
- **#16 DeepMimic: Example-Guided Deep RL of Physics-Based Character Skills** (Peng et al., 2018)
</details>

<details>
<summary><b>Stage 6: Teleoperation & Imitation (#17 to #18)</b></summary>

- **#17 Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA)** (Zhao et al., 2023)
- **#18 Universal Manipulation Interface (UMI): In-The-Wild Robot Teaching** (Chi et al., 2024)
</details>

<details>
<summary><b>Stage 7: Real2Sim2Real (#19 to #20)</b></summary>

- **#19 3D Gaussian Splatting for Real-Time Radiance Field Rendering** (Kerbl et al., 2023)
- **#20 RialTo: Reconciling Reality through Simulation (Real-to-Sim-to-Real)** (Torne et al., 2024)
</details>

<details>
<summary><b>Stage 8: Vision-Language Models (#21 to #22)</b></summary>

- **#21 CLIP & SigLIP Contrastive Vision-Language Pretraining** (Radford et al., 2021; Zhai et al., 2023)
- **#22 LLaVA & PaliGemma Vision-Language Connectors** (Liu et al., 2023; Beyer et al., 2024)
</details>

<details>
<summary><b>Stage 9: VLAs & Robot Foundation Models (#23 to #26)</b></summary>

- **#23 RT-1 & RT-2: Robotics Transformers & Web-to-Action Transfer** (Brohan et al., 2023)
- **#24 Octo & OpenVLA: Open-Source Generalist Robot Policies** (Octo Team, 2024; Kim et al., 2024)
- **#25 pi0 (Flow-Matching VLA) & FAST Action Tokenization** (Black et al., 2024; Pertsch et al., 2025)
- **#26 pi0.5 & GR00T N1: Open-World & Dual-System Humanoid VLAs** (Physical Intelligence, 2025; NVIDIA, 2025)
</details>

Award papers (ICRA, CoRL, RSS) are reading only, in `extras/`. The final integrated project is in `capstone/`.

---

## Repository Layout

```
papers/NN_name/     One folder per paper, in learning order
  README.md           Paper breakdown and understanding
  model.py            Your implementation (TODOs)
  solution.py         Reference solution
  tests.py            Unit tests (pytest)
  train_sanity.py     Shape, gradient and one-batch overfit gate
  NN-name.ipynb       Notebook for plots and experiments
  sim/ or lab/        Simulation test or lab that uses this paper
extras/             Award papers, reading only
capstone/           Final integrated project
assets/             Shared robots (mjcf, urdf, usd), scenes, meshes, textures
sim/                Shared simulator helpers
core/  sanity/      Reusable verified blocks and the shared test harness
teleop/             Phone and webcam teleop capture
envs/               Mac M4 and RTX 4090 setup (personal notes go in envs/local/)
tracker/            Progress app
```

---

## Quick Start

```bash
bash scripts/setup_mac.sh            # MacBook M4 Air
bash scripts/setup_gpu.sh            # Ubuntu 24.04 + RTX 4090
python scripts/serve.py              # progress app at http://127.0.0.1:8765 (or open tracker/index.html)
pytest papers/01_attention_rope      # test your TODO code
MODEL_IMPL=solution pytest papers/01_attention_rope   # test the reference solution
```

---

## Hardware

* **Cloud GPU:** Ubuntu 24.04, RTX 4090, used over VS Code Remote-SSH for parallel RL, Isaac Lab, MJ Lab and VLM / VLA work.
* **MacBook M4 Air:** reading, small PyTorch modules, MuJoCo viewer, webcam and phone teleop capture.

---

## Learn Alongside

CleanRL, Hugging Face Deep RL Course, PythonRobotics (quick revision only), Diffusion Policy, LeRobot.

## License

MIT. See [LICENSE](LICENSE).

window.CURRICULUM = {
  "meta": {
    "title": "Spark: Robot Learning Curriculum",
    "subtitle": "Transformers -> Diffusion/Flow -> RL & Locomotion Sim2Real -> Teleop -> Real2Sim2Real -> VLMs -> VLAs",
    "stages": 9
  },
  "tracks": [
    {
      "id": "found",
      "name": "Foundations (Transformers, Diffusion, Flow)"
    },
    {
      "id": "rl",
      "name": "RL and Locomotion"
    },
    {
      "id": "sim",
      "name": "Simulation"
    },
    {
      "id": "s2r",
      "name": "Sim2Real / Real2Sim2Real"
    },
    {
      "id": "teleop",
      "name": "Teleop and Imitation"
    },
    {
      "id": "vlm",
      "name": "VLM"
    },
    {
      "id": "vla",
      "name": "VLA and Robot Foundation Models"
    },
    {
      "id": "awards",
      "name": "Extras: ICRA / CoRL / RSS Best Papers"
    }
  ],
  "items": [
    {
      "id": "R01",
      "title": "PythonRobotics Quick Revision (Planning, SLAM, Control)",
      "short": "PythonRobotics Refresh",
      "authors": "Atsushi Sakai et al.",
      "year": 2018,
      "url": "https://github.com/AtsushiSakai/PythonRobotics",
      "track": "found",
      "type": "revise",
      "machine": "mac",
      "hours": 1,
      "prereqs": [],
      "folder": "",
      "keywords": [
        "slam",
        "planning",
        "control",
        "revision"
      ],
      "quiz": [
        {
          "q": "Why does MPC outperform pure PID on constrained robot trajectories?",
          "a": "MPC optimizes over a finite horizon while explicitly enforcing state and actuator constraints."
        }
      ],
      "stage": 1
    },
    {
      "id": "01",
      "title": "Attention Is All You Need + RoPE",
      "short": "Transformer + RoPE",
      "authors": "Vaswani et al. / Su et al.",
      "year": 2017,
      "url": "https://arxiv.org/abs/1706.03762",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 3,
      "prereqs": [],
      "folder": "papers/01_attention_rope",
      "keywords": [
        "transformer",
        "attention",
        "rope"
      ],
      "quiz": [
        {
          "q": "Why scale dot-product attention by 1/sqrt(d_k)?",
          "a": "To keep softmax logits unit-variance as head dimension d_k grows, avoiding vanishing gradients."
        },
        {
          "q": "What key property does RoPE give relative to sinusoidal absolute embeddings?",
          "a": "Dot product Q_m^T K_n depends only on relative offset (m - n) via 2D rotations."
        },
        {
          "q": "Why is Pre-LN preferred over Post-LN in deep transformers?",
          "a": "Residual path stays unobstructed, stabilizing gradient flow without heavy warmup."
        },
        {
          "q": "What is the tensor shape of multi-head Q, K, V before attention?",
          "a": "(B, H, T, d_head) where D = H * d_head."
        },
        {
          "q": "How is causal masking applied to attention scores?",
          "a": "Add -inf to upper-triangular positions j > i before softmax."
        }
      ],
      "stage": 1
    },
    {
      "id": "02",
      "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)",
      "short": "Vision Transformer (ViT)",
      "authors": "Dosovitskiy et al.",
      "year": 2020,
      "url": "https://arxiv.org/abs/2010.11929",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 2.5,
      "prereqs": [
        "01"
      ],
      "folder": "papers/02_vit",
      "keywords": [
        "vit",
        "vision",
        "patches"
      ],
      "quiz": [
        {
          "q": "How does ViT convert an image (B, C, H, W) into a token sequence?",
          "a": "Patchify with stride=P conv2d or reshape into N=(H/P)*(W/P) patches projected to D."
        },
        {
          "q": "Why do robotics VLAs often prefer patch tokens over a single [CLS] token?",
          "a": "Spatial patch tokens preserve object locations needed for manipulation and spatial grounding."
        }
      ],
      "stage": 1
    },
    {
      "id": "03",
      "title": "LoRA: Low-Rank Adaptation of Large Language Models",
      "short": "LoRA",
      "authors": "Hu et al.",
      "year": 2021,
      "url": "https://arxiv.org/abs/2106.09685",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 2.5,
      "prereqs": [
        "01"
      ],
      "folder": "papers/03_lora",
      "keywords": [
        "lora",
        "peft",
        "finetuning"
      ],
      "quiz": [
        {
          "q": "How is the LoRA delta weight initialized so training starts from the pretrained model?",
          "a": "Matrix A is Gaussian/Kaiming initialized and matrix B is zero-initialized, so B@A = 0 at step 0."
        },
        {
          "q": "Why can LoRA be merged into base weights at inference with zero latency overhead?",
          "a": "Because W_eff = W_0 + (alpha/r) * B @ A is linear."
        }
      ],
      "stage": 1
    },
    {
      "id": "04",
      "title": "Denoising Diffusion Probabilistic Models (DDPM)",
      "short": "DDPM",
      "authors": "Ho et al.",
      "year": 2020,
      "url": "https://arxiv.org/abs/2006.11239",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 3.5,
      "prereqs": [
        "01"
      ],
      "folder": "papers/04_ddpm",
      "keywords": [
        "diffusion",
        "ddpm",
        "noise-prediction"
      ],
      "quiz": [
        {
          "q": "What closed-form property lets DDPM sample x_t directly from x_0?",
          "a": "x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1 - alpha_bar_t)*eps."
        },
        {
          "q": "Why does DDPM predict noise epsilon instead of x_0 directly?",
          "a": "Noise prediction acts as a variance-weighted score estimator and stabilizes training."
        }
      ],
      "stage": 2
    },
    {
      "id": "05",
      "title": "DDIM & Classifier-Free Diffusion Guidance",
      "short": "DDIM + CFG",
      "authors": "Song et al. / Ho & Salimans",
      "year": 2020,
      "url": "https://arxiv.org/abs/2010.02502",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 3,
      "prereqs": [
        "04"
      ],
      "folder": "papers/05_ddim_cfg",
      "keywords": [
        "ddim",
        "cfg",
        "sampling"
      ],
      "quiz": [
        {
          "q": "How does DDIM cut sampling from 1000 steps to ~10-50 steps?",
          "a": "It uses a non-Markovian deterministic (eta=0) update that shares the same marginals as DDPM."
        },
        {
          "q": "Write the Classifier-Free Guidance combination formula.",
          "a": "eps_hat = eps_uncond + w * (eps_cond - eps_uncond)."
        }
      ],
      "stage": 2
    },
    {
      "id": "L01",
      "title": "Lab: 2D Multimodal & Push-T Toy Diffusion Sandbox",
      "short": "Lab: Toy Diffusion",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "found",
      "type": "lab",
      "machine": "mac",
      "hours": 2.5,
      "prereqs": [
        "04",
        "05"
      ],
      "folder": "papers/05_ddim_cfg/lab",
      "keywords": [
        "ddpm",
        "ddim",
        "multimodal"
      ],
      "quiz": [
        {
          "q": "Why does an MSE regression policy fail on a 2-mode fork while DDPM succeeds?",
          "a": "MSE averages both modes into an invalid middle action; diffusion samples from one mode."
        }
      ],
      "stage": 2
    },
    {
      "id": "06",
      "title": "Flow Matching for Generative Modeling",
      "short": "Flow Matching",
      "authors": "Lipman et al.",
      "year": 2022,
      "url": "https://arxiv.org/abs/2210.02747",
      "track": "found",
      "type": "paper",
      "machine": "mac",
      "hours": 3,
      "prereqs": [
        "04",
        "05"
      ],
      "folder": "papers/06_flow_matching",
      "keywords": [
        "flow-matching",
        "ot",
        "cnf"
      ],
      "quiz": [
        {
          "q": "What is the Optimal Transport linear interpolation path between x_0 (noise) and x_1 (data)?",
          "a": "x_t = (1 - t)*x_0 + t*x_1, with constant target velocity u_t = x_1 - x_0."
        },
        {
          "q": "Why does Flow Matching require fewer ODE integration steps than DDPM?",
          "a": "Straight OT trajectories have near-constant velocity, reducing Euler discretization error."
        }
      ],
      "stage": 2
    },
    {
      "id": "07",
      "title": "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
      "short": "Diffusion Policy",
      "authors": "Chi et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2303.04137",
      "track": "teleop",
      "type": "paper",
      "machine": "mac",
      "hours": 3.5,
      "prereqs": [
        "05",
        "06"
      ],
      "folder": "papers/07_diffusion_policy",
      "keywords": [
        "diffusion-policy",
        "action-chunking",
        "receding-horizon"
      ],
      "quiz": [
        {
          "q": "What is receding-horizon action chunking in Diffusion Policy?",
          "a": "Predict T_p future actions, execute T_a <= T_p steps, then replan from new observations."
        },
        {
          "q": "Why does Diffusion Policy use FiLM conditioning on observation embeddings?",
          "a": "FiLM modulates feature scale and shift per denoising step k and observation context."
        }
      ],
      "stage": 2
    },
    {
      "id": "L02",
      "title": "Lab: Flow-Matching vs DDPM Action Head on Push-T",
      "short": "Lab: Flow vs DDPM",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "found",
      "type": "lab",
      "machine": "both",
      "hours": 2.5,
      "prereqs": [
        "06",
        "07"
      ],
      "folder": "papers/07_diffusion_policy/lab",
      "keywords": [
        "flow-matching",
        "ddpm",
        "benchmark"
      ],
      "quiz": [],
      "stage": 2
    },
    {
      "id": "E02",
      "title": "NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration",
      "short": "NoMaD (ICRA 2024 Best Paper)",
      "authors": "Sridhar et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2310.07896",
      "track": "awards",
      "type": "award",
      "machine": "both",
      "hours": 0,
      "prereqs": [
        "07"
      ],
      "folder": "extras/E02_nomad",
      "award": "ICRA 2024 Best Conference Paper Award",
      "keywords": [
        "navigation",
        "diffusion",
        "icra-best-paper"
      ],
      "quiz": [],
      "stage": 2
    },
    {
      "id": "R02",
      "title": "Hugging Face Deep RL Course Quick Revision",
      "short": "HF Deep RL Refresh",
      "authors": "Hugging Face",
      "year": 2023,
      "url": "https://huggingface.co/learn/deep-rl-course",
      "track": "rl",
      "type": "revise",
      "machine": "mac",
      "hours": 1,
      "prereqs": [],
      "folder": "",
      "keywords": [
        "rl",
        "ppo",
        "revision"
      ],
      "quiz": [],
      "stage": 3
    },
    {
      "id": "08",
      "title": "Proximal Policy Optimization (PPO) + GAE",
      "short": "PPO + GAE",
      "authors": "Schulman et al.",
      "year": 2017,
      "url": "https://arxiv.org/abs/1707.06347",
      "track": "rl",
      "type": "paper",
      "machine": "mac",
      "hours": 3,
      "prereqs": [
        "01"
      ],
      "folder": "papers/08_ppo_gae",
      "keywords": [
        "ppo",
        "gae",
        "cleanrl"
      ],
      "quiz": [
        {
          "q": "What does the clipped surrogate objective prevent in PPO?",
          "a": "Large destructive policy updates where probability ratio r_t(theta) leaves [1-eps, 1+eps]."
        },
        {
          "q": "How does GAE lambda trade off bias vs variance?",
          "a": "lambda=0 gives low-variance 1-step TD; lambda=1 gives unbiased high-variance Monte Carlo returns."
        }
      ],
      "stage": 3
    },
    {
      "id": "09",
      "title": "Soft Actor-Critic (SAC)",
      "short": "SAC",
      "authors": "Haarnoja et al.",
      "year": 2018,
      "url": "https://arxiv.org/abs/1801.01290",
      "track": "rl",
      "type": "paper",
      "machine": "mac",
      "hours": 2.5,
      "prereqs": [
        "08"
      ],
      "folder": "papers/09_sac",
      "keywords": [
        "sac",
        "off-policy",
        "maximum-entropy"
      ],
      "quiz": [
        {
          "q": "Why does SAC use two Q-networks and take their minimum?",
          "a": "Clipped double-Q mitigates overestimation bias in continuous Bellman backups."
        }
      ],
      "stage": 3
    },
    {
      "id": "L03",
      "title": "Lab: CleanRL-Style PPO & SAC on MuJoCo Continuous Control",
      "short": "Lab: CleanRL MuJoCo",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "https://github.com/vwxyzjn/cleanrl",
      "track": "rl",
      "type": "lab",
      "machine": "both",
      "hours": 2.5,
      "prereqs": [
        "08",
        "09"
      ],
      "folder": "papers/09_sac/sim",
      "keywords": [
        "cleanrl",
        "mujoco",
        "ppo",
        "sac"
      ],
      "quiz": [],
      "stage": 3
    },
    {
      "id": "10",
      "title": "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning",
      "short": "Walk in Minutes (Isaac Gym)",
      "authors": "Rudin et al.",
      "year": 2021,
      "url": "https://arxiv.org/abs/2109.11978",
      "track": "sim",
      "type": "paper",
      "machine": "gpu",
      "hours": 4,
      "prereqs": [
        "08"
      ],
      "folder": "papers/10_parallel_locomotion",
      "keywords": [
        "isaac-gym",
        "quadruped",
        "curriculum",
        "ppo"
      ],
      "quiz": [
        {
          "q": "Why does massive GPU parallelism (4096 envs) make on-policy PPO practical for locomotion?",
          "a": "Millions of transitions per minute eliminate replay-buffer sample-efficiency bottlenecks."
        }
      ],
      "stage": 4
    },
    {
      "id": "L04",
      "title": "Lab: Quadruped (Go2/ANYmal) Parallel PPO in Isaac Lab / MJX",
      "short": "Lab: Quadruped PPO",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "sim",
      "type": "lab",
      "machine": "gpu",
      "hours": 5,
      "prereqs": [
        "10",
        "L03"
      ],
      "folder": "papers/10_parallel_locomotion/sim",
      "keywords": [
        "quadruped",
        "isaac-lab",
        "mjx"
      ],
      "quiz": [],
      "stage": 4
    },
    {
      "id": "E03",
      "title": "PoliFormer: Scaling On-Policy RL with Transformers Results in Masterful Navigators",
      "short": "PoliFormer (CoRL 2024 Best Paper)",
      "authors": "Zeng et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2406.20083",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "01",
        "08"
      ],
      "folder": "extras/E03_poliformer",
      "award": "CoRL 2024 Outstanding Paper Award",
      "keywords": [
        "transformer-rl",
        "navigation",
        "corl-best-paper"
      ],
      "quiz": [],
      "stage": 4
    },
    {
      "id": "11",
      "title": "Domain Randomization & Actuator Modeling (Tobin 2017 + Hwangbo 2019)",
      "short": "DR + Actuator Net",
      "authors": "Tobin et al. / Hwangbo et al.",
      "year": 2019,
      "url": "https://arxiv.org/abs/1901.08652",
      "track": "s2r",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "10"
      ],
      "folder": "papers/11_domain_rand_actuator",
      "keywords": [
        "sim2real",
        "domain-randomization",
        "actuator-net"
      ],
      "quiz": [
        {
          "q": "Why did rigid-body torque simulation fail to transfer to ANYmal without an Actuator Net?",
          "a": "Real series-elastic/gear actuators have latency, friction, and bandwidth limits absent in ideal torque models."
        }
      ],
      "stage": 4
    },
    {
      "id": "12",
      "title": "RMA: Rapid Motor Adaptation for Legged Robots",
      "short": "RMA",
      "authors": "Kumar et al.",
      "year": 2021,
      "url": "https://arxiv.org/abs/2107.04034",
      "track": "s2r",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "11"
      ],
      "folder": "papers/12_rma",
      "keywords": [
        "rma",
        "adaptation",
        "quadruped",
        "sim2real"
      ],
      "quiz": [
        {
          "q": "How are Phase 1 and Phase 2 trained in RMA?",
          "a": "Phase 1 trains base policy with privileged extrinsics z_t via RL; Phase 2 trains 1D-CNN adaptation module via supervised MSE to predict z_t from state-action history."
        }
      ],
      "stage": 4
    },
    {
      "id": "L05",
      "title": "Lab: Domain Randomization Sweep + Online Adaptation Eval",
      "short": "Lab: DR + RMA Eval",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "s2r",
      "type": "lab",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "11",
        "12",
        "L04"
      ],
      "folder": "papers/12_rma/sim",
      "keywords": [
        "sim2real",
        "ablation",
        "rma"
      ],
      "quiz": [],
      "stage": 4
    },
    {
      "id": "13",
      "title": "Teacher-Student & Perceptive Quadruped Locomotion (Lee 2020 + Miki 2022)",
      "short": "Perceptive Locomotion",
      "authors": "Lee et al. / Miki et al.",
      "year": 2022,
      "url": "https://arxiv.org/abs/2201.08117",
      "track": "s2r",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "12"
      ],
      "folder": "papers/13_perceptive_locomotion",
      "keywords": [
        "teacher-student",
        "exteroception",
        "tcn",
        "attention"
      ],
      "quiz": [
        {
          "q": "How does Miki et al. 2022 survive noisy/corrupted depth cameras outdoors?",
          "a": "Attention-based belief encoder fuses proprioception and exteroception, falling back on proprioception when depth degrades."
        }
      ],
      "stage": 4
    },
    {
      "id": "14",
      "title": "AMP: Adversarial Motion Priors for Stylized Physics-Based Control",
      "short": "AMP",
      "authors": "Peng et al.",
      "year": 2021,
      "url": "https://arxiv.org/abs/2104.02180",
      "track": "rl",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "08",
        "10"
      ],
      "folder": "papers/14_amp",
      "keywords": [
        "amp",
        "motion-prior",
        "gail",
        "locomotion"
      ],
      "quiz": [
        {
          "q": "Why is AMP easier to scale than DeepMimic for natural gaits?",
          "a": "AMP uses an adversarial discriminator over unstructured clips instead of phase-aligned trajectory tracking."
        }
      ],
      "stage": 4
    },
    {
      "id": "L06",
      "title": "Lab: Rough-Terrain Quadruped Policy with Proprioceptive History",
      "short": "Lab: Rough Terrain",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "s2r",
      "type": "lab",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "13",
        "14"
      ],
      "folder": "papers/14_amp/sim",
      "keywords": [
        "terrain",
        "quadruped",
        "teacher-student"
      ],
      "quiz": [],
      "stage": 4
    },
    {
      "id": "E05",
      "title": "Robot Parkour Learning",
      "short": "Robot Parkour (CoRL 2023 Finalist)",
      "authors": "Zhuang et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2309.05665",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "13"
      ],
      "folder": "extras/E05_robot_parkour",
      "award": "CoRL 2023 Oral / Best Paper Finalist",
      "keywords": [
        "parkour",
        "quadruped",
        "vision",
        "corl"
      ],
      "quiz": [],
      "stage": 4
    },
    {
      "id": "15",
      "title": "Humanoid Locomotion as Next Token Prediction",
      "short": "Humanoid Next-Token",
      "authors": "Radosavovic et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2402.19469",
      "track": "rl",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "01",
        "10"
      ],
      "folder": "papers/15_humanoid_next_token",
      "keywords": [
        "humanoid",
        "transformer",
        "autoregressive"
      ],
      "quiz": [
        {
          "q": "How does modality-aligned prediction handle trajectories with missing modalities?",
          "a": "Each token predicts the next token of the same modality conditioned on all available history."
        }
      ],
      "stage": 5
    },
    {
      "id": "16",
      "title": "DeepMimic: Example-Guided Deep RL of Physics-Based Character Skills",
      "short": "DeepMimic",
      "authors": "Peng et al.",
      "year": 2018,
      "url": "https://arxiv.org/abs/1804.02717",
      "track": "rl",
      "type": "paper",
      "machine": "gpu",
      "hours": 2.5,
      "prereqs": [
        "08",
        "14"
      ],
      "folder": "papers/16_deepmimic",
      "keywords": [
        "humanoid",
        "mocap",
        "imitation"
      ],
      "quiz": [],
      "stage": 5
    },
    {
      "id": "L07",
      "title": "Lab: Unitree G1 / H1 Standing & Walking in MuJoCo / Isaac Lab",
      "short": "Lab: Humanoid G1/H1",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "rl",
      "type": "lab",
      "machine": "gpu",
      "hours": 3.5,
      "prereqs": [
        "15",
        "16"
      ],
      "folder": "papers/16_deepmimic/sim",
      "keywords": [
        "humanoid",
        "g1",
        "mujoco",
        "isaac-lab"
      ],
      "quiz": [],
      "stage": 5
    },
    {
      "id": "17",
      "title": "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA)",
      "short": "ACT / ALOHA",
      "authors": "Zhao et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2304.13705",
      "track": "teleop",
      "type": "paper",
      "machine": "both",
      "hours": 3,
      "prereqs": [
        "01",
        "02"
      ],
      "folder": "papers/17_act_aloha",
      "keywords": [
        "act",
        "aloha",
        "cvae",
        "action-chunking"
      ],
      "quiz": [
        {
          "q": "Why does ACT pair action chunking with a CVAE latent z?",
          "a": "Action chunking cuts compounding horizon errors, while CVAE captures multimodal human demonstration styles."
        }
      ],
      "stage": 6
    },
    {
      "id": "18",
      "title": "Universal Manipulation Interface (UMI): In-The-Wild Robot Teaching",
      "short": "UMI",
      "authors": "Chi et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2402.10329",
      "track": "teleop",
      "type": "paper",
      "machine": "mac",
      "hours": 2.5,
      "prereqs": [
        "07",
        "17"
      ],
      "folder": "papers/18_umi",
      "keywords": [
        "umi",
        "teleop",
        "relative-trajectory"
      ],
      "quiz": [],
      "stage": 6
    },
    {
      "id": "L08",
      "title": "Lab: Phone IMU/Touch + Webcam Teleop Capture -> LeRobot Dataset -> ACT",
      "short": "Lab: Phone+Webcam Teleop",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "teleop",
      "type": "lab",
      "machine": "phone+webcam",
      "hours": 3.5,
      "prereqs": [
        "17",
        "18"
      ],
      "folder": "papers/18_umi/lab",
      "keywords": [
        "teleop",
        "phone",
        "webcam",
        "lerobot"
      ],
      "quiz": [],
      "stage": 6
    },
    {
      "id": "E06",
      "title": "Robo-DM: Data Management for Large Robot Datasets",
      "short": "Robo-DM (ICRA 2025 Best Paper)",
      "authors": "Chen et al.",
      "year": 2025,
      "url": "https://ieee-icra.org/",
      "track": "awards",
      "type": "award",
      "machine": "mac",
      "hours": 0,
      "prereqs": [
        "17"
      ],
      "folder": "extras/E06_robo_dm",
      "award": "ICRA 2025 Best Paper Award on Robot Learning",
      "keywords": [
        "dataset",
        "compression",
        "icra-best-paper"
      ],
      "quiz": [],
      "stage": 6
    },
    {
      "id": "E07",
      "title": "D(R, O) Grasp: Unified Representation for Cross-Embodiment Dexterous Grasping",
      "short": "D(R,O) Grasp (ICRA 2025 Best Paper)",
      "authors": "Wei et al.",
      "year": 2025,
      "url": "https://www.ieee-ras.org/",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "17"
      ],
      "folder": "extras/E07_dro_grasp",
      "award": "ICRA 2025 Best Paper Award on Manipulation and Locomotion",
      "keywords": [
        "grasping",
        "cross-embodiment",
        "icra-best-paper"
      ],
      "quiz": [],
      "stage": 6
    },
    {
      "id": "19",
      "title": "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
      "short": "3D Gaussian Splatting",
      "authors": "Kerbl et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2308.04079",
      "track": "s2r",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "02"
      ],
      "folder": "papers/19_gaussian_splatting",
      "keywords": [
        "3dgs",
        "real2sim",
        "rendering"
      ],
      "quiz": [],
      "stage": 7
    },
    {
      "id": "20",
      "title": "RialTo: Reconciling Reality through Simulation (Real-to-Sim-to-Real)",
      "short": "RialTo",
      "authors": "Torne et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2403.03949",
      "track": "s2r",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "08",
        "19"
      ],
      "folder": "papers/20_rialto",
      "keywords": [
        "real2sim2real",
        "digital-twin",
        "inverse-distillation"
      ],
      "quiz": [],
      "stage": 7
    },
    {
      "id": "L09",
      "title": "Lab: Phone Scene Capture -> MuJoCo Digital Twin -> RL Refinement",
      "short": "Lab: Real2Sim2Real Twin",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "s2r",
      "type": "lab",
      "machine": "both",
      "hours": 3,
      "prereqs": [
        "19",
        "20",
        "L08"
      ],
      "folder": "papers/20_rialto/sim",
      "keywords": [
        "real2sim2real",
        "mujoco",
        "digital-twin"
      ],
      "quiz": [],
      "stage": 7
    },
    {
      "id": "21",
      "title": "CLIP & SigLIP Contrastive Vision-Language Pretraining",
      "short": "CLIP + SigLIP",
      "authors": "Radford et al. / Zhai et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2303.15343",
      "track": "vlm",
      "type": "paper",
      "machine": "both",
      "hours": 3,
      "prereqs": [
        "02"
      ],
      "folder": "papers/21_clip_siglip",
      "keywords": [
        "clip",
        "siglip",
        "contrastive"
      ],
      "quiz": [
        {
          "q": "Why does SigLIP replace CLIP's InfoNCE softmax with pairwise sigmoid loss?",
          "a": "Eliminates global batch normalization across devices, scaling cleanly across batch sizes."
        }
      ],
      "stage": 8
    },
    {
      "id": "22",
      "title": "LLaVA & PaliGemma Vision-Language Connectors",
      "short": "LLaVA / PaliGemma",
      "authors": "Liu et al. / Beyer et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2407.07726",
      "track": "vlm",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "03",
        "21"
      ],
      "folder": "papers/22_llava_paligemma",
      "keywords": [
        "vlm",
        "llava",
        "paligemma",
        "projector"
      ],
      "quiz": [],
      "stage": 8
    },
    {
      "id": "L10",
      "title": "Lab: Minimal VLM Visual-Question & Spatial Grounding Probe",
      "short": "Lab: VLM Grounding",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "vlm",
      "type": "lab",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "21",
        "22"
      ],
      "folder": "papers/22_llava_paligemma/lab",
      "keywords": [
        "vlm",
        "spatial-grounding"
      ],
      "quiz": [],
      "stage": 8
    },
    {
      "id": "E04",
      "title": "Distilled Feature Fields Enable Few-Shot Language-Guided Manipulation (F3RM)",
      "short": "F3RM (CoRL 2023 Best Paper)",
      "authors": "Shen et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2308.07931",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "21"
      ],
      "folder": "extras/E04_f3rm",
      "award": "CoRL 2023 Best Paper Award",
      "keywords": [
        "nerf",
        "clip",
        "corl-best-paper"
      ],
      "quiz": [],
      "stage": 8
    },
    {
      "id": "23",
      "title": "RT-1 & RT-2: Robotics Transformers & Web-to-Action Transfer",
      "short": "RT-1 + RT-2",
      "authors": "Brohan et al.",
      "year": 2023,
      "url": "https://arxiv.org/abs/2307.15818",
      "track": "vla",
      "type": "paper",
      "machine": "both",
      "hours": 3,
      "prereqs": [
        "22"
      ],
      "folder": "papers/23_rt1_rt2",
      "keywords": [
        "rt1",
        "rt2",
        "vla",
        "action-tokens"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "24",
      "title": "Octo & OpenVLA: Open-Source Generalist Robot Policies",
      "short": "Octo + OpenVLA",
      "authors": "Octo Team / Kim et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2406.09246",
      "track": "vla",
      "type": "paper",
      "machine": "gpu",
      "hours": 3.5,
      "prereqs": [
        "03",
        "23"
      ],
      "folder": "papers/24_octo_openvla",
      "keywords": [
        "octo",
        "openvla",
        "lora",
        "oxe"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "L11",
      "title": "Lab: Action Binning Tokenizer & OpenVLA Inference Probe",
      "short": "Lab: OpenVLA Probe",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "vla",
      "type": "lab",
      "machine": "gpu",
      "hours": 2.5,
      "prereqs": [
        "23",
        "24"
      ],
      "folder": "papers/24_octo_openvla/lab",
      "keywords": [
        "openvla",
        "tokenization"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "E01",
      "title": "Open X-Embodiment: Robotic Learning Datasets and RT-X Models",
      "short": "Open X-Embodiment (ICRA 2024 Best Paper)",
      "authors": "OXE Collaboration",
      "year": 2023,
      "url": "https://arxiv.org/abs/2310.08864",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "23"
      ],
      "folder": "extras/E01_open_x_embodiment",
      "award": "ICRA 2024 Best Conference Paper Award",
      "keywords": [
        "oxe",
        "rt-x",
        "icra-best-paper"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "25",
      "title": "pi0 (Flow-Matching VLA) & FAST Action Tokenization",
      "short": "pi0 + FAST",
      "authors": "Black et al. / Pertsch et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/2410.24164",
      "track": "vla",
      "type": "paper",
      "machine": "gpu",
      "hours": 3.5,
      "prereqs": [
        "06",
        "24"
      ],
      "folder": "papers/25_pi0_fast",
      "keywords": [
        "pi0",
        "flow-matching",
        "fast",
        "dct"
      ],
      "quiz": [
        {
          "q": "Why does pi0 pair a PaliGemma VLM with a separate flow-matching action expert?",
          "a": "Preserves internet-scale VLM semantics while generating smooth 50 Hz continuous action chunks."
        },
        {
          "q": "How does FAST solve autoregressive copying on high-frequency action data?",
          "a": "Applies DCT + BPE compression so tokens represent frequency modes instead of correlated raw steps."
        }
      ],
      "stage": 9
    },
    {
      "id": "26",
      "title": "pi0.5 & GR00T N1: Open-World & Dual-System Humanoid VLAs",
      "short": "pi0.5 + GR00T N1",
      "authors": "Physical Intelligence / NVIDIA",
      "year": 2025,
      "url": "https://arxiv.org/abs/2504.16054",
      "track": "vla",
      "type": "paper",
      "machine": "gpu",
      "hours": 3,
      "prereqs": [
        "25"
      ],
      "folder": "papers/26_pi05_groot",
      "keywords": [
        "pi0.5",
        "groot-n1",
        "system1-system2"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "L12",
      "title": "Lab: Flow-Matching Action Expert + FAST DCT Compression Benchmark",
      "short": "Lab: pi0 Expert + FAST",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "vla",
      "type": "lab",
      "machine": "gpu",
      "hours": 2.5,
      "prereqs": [
        "25",
        "26"
      ],
      "folder": "papers/26_pi05_groot/lab",
      "keywords": [
        "pi0",
        "fast",
        "dct"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "E08",
      "title": "Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning",
      "short": "Reactive Diffusion Policy (RSS 2025)",
      "authors": "Xue et al.",
      "year": 2025,
      "url": "https://arxiv.org/abs/2503.02881",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "07"
      ],
      "folder": "extras/E08_reactive_diffusion_policy",
      "award": "RSS 2025 Outstanding Student Paper Award",
      "keywords": [
        "tactile",
        "diffusion-policy",
        "rss-best-paper"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "L13",
      "title": "Capstone Lab: LoRA VLA Fine-Tune on Teleop Data OR Sim2Real Humanoid Eval",
      "short": "Capstone: VLA or Humanoid",
      "authors": "Spark Lab",
      "year": 2026,
      "url": "",
      "track": "vla",
      "type": "lab",
      "machine": "both",
      "hours": 9,
      "prereqs": [
        "L07",
        "L08",
        "L09",
        "L12"
      ],
      "folder": "capstone",
      "keywords": [
        "capstone",
        "lora",
        "sim2real"
      ],
      "quiz": [],
      "stage": 9
    },
    {
      "id": "E09",
      "title": "Fabrica: Dual-Arm Assembly via Integrated Planning and Learning",
      "short": "Fabrica (CoRL 2025 Best Paper)",
      "authors": "CoRL 2025",
      "year": 2025,
      "url": "https://www.corl.org/",
      "track": "awards",
      "type": "award",
      "machine": "gpu",
      "hours": 0,
      "prereqs": [
        "17"
      ],
      "folder": "extras/E09_fabrica",
      "award": "CoRL 2025 Best Paper Award",
      "keywords": [
        "assembly",
        "bimanual",
        "corl-best-paper"
      ],
      "quiz": [],
      "stage": 9
    }
  ],
  "stages": [
    {
      "stage": 1,
      "title": "Transformers & Adaptation",
      "focus": "Attention, RoPE, ViT, LoRA"
    },
    {
      "stage": 2,
      "title": "Diffusion & Flow Matching",
      "focus": "DDPM, DDIM, CFG, Flow Matching, Diffusion Policy"
    },
    {
      "stage": 3,
      "title": "RL for Continuous Control",
      "focus": "PPO + GAE, SAC, MuJoCo"
    },
    {
      "stage": 4,
      "title": "Quadruped Locomotion & Sim2Real",
      "focus": "Parallel sim RL, domain randomization, RMA, perceptive locomotion, AMP"
    },
    {
      "stage": 5,
      "title": "Humanoid Locomotion",
      "focus": "Next-token humanoid control, DeepMimic"
    },
    {
      "stage": 6,
      "title": "Teleoperation & Imitation",
      "focus": "ACT / ALOHA, UMI, phone and webcam teleop"
    },
    {
      "stage": 7,
      "title": "Real2Sim2Real",
      "focus": "3D Gaussian Splatting, RialTo digital twins"
    },
    {
      "stage": 8,
      "title": "Vision-Language Models",
      "focus": "CLIP, SigLIP, LLaVA, PaliGemma"
    },
    {
      "stage": 9,
      "title": "VLAs & Robot Foundation Models",
      "focus": "RT-1/2, Octo, OpenVLA, pi0, FAST, pi0.5, GR00T N1"
    }
  ]
};

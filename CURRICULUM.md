# Curriculum: Papers by Stage

Papers are implemented in order. Each paper folder `papers/NN_name/` holds a README that explains the paper, then `model.py` (your TODOs), `solution.py`, `tests.py`, `train_sanity.py` and a notebook. Simulation tests and labs live inside the paper they exercise (`sim/` or `lab/`). Award papers are reading only, in `extras/`.


## Stage 1: Transformers & Adaptation
Attention, RoPE, ViT, LoRA

- `R01` (revise) PythonRobotics Quick Revision (Planning, SLAM, Control)
- `01` (paper) Attention Is All You Need + RoPE `papers/01_attention_rope/`
- `02` (paper) An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT) `papers/02_vit/`
- `03` (paper) LoRA: Low-Rank Adaptation of Large Language Models `papers/03_lora/`

## Stage 2: Diffusion & Flow Matching
DDPM, DDIM, CFG, Flow Matching, Diffusion Policy

- `04` (paper) Denoising Diffusion Probabilistic Models (DDPM) `papers/04_ddpm/`
- `05` (paper) DDIM & Classifier-Free Diffusion Guidance `papers/05_ddim_cfg/`
- `L01` (lab) Lab: 2D Multimodal & Push-T Toy Diffusion Sandbox `papers/05_ddim_cfg/lab/`
- `06` (paper) Flow Matching for Generative Modeling `papers/06_flow_matching/`
- `07` (paper) Diffusion Policy: Visuomotor Policy Learning via Action Diffusion `papers/07_diffusion_policy/`
- `L02` (lab) Lab: Flow-Matching vs DDPM Action Head on Push-T `papers/07_diffusion_policy/lab/`
- `E02` (extra) NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration `extras/E02_nomad/`

## Stage 3: RL for Continuous Control
PPO + GAE, SAC, MuJoCo

- `R02` (revise) Hugging Face Deep RL Course Quick Revision
- `08` (paper) Proximal Policy Optimization (PPO) + GAE `papers/08_ppo_gae/`
- `09` (paper) Soft Actor-Critic (SAC) `papers/09_sac/`
- `L03` (lab) Lab: CleanRL-Style PPO & SAC on MuJoCo Continuous Control `papers/09_sac/sim/`

## Stage 4: Quadruped Locomotion & Sim2Real
Parallel sim RL, domain randomization, RMA, perceptive locomotion, AMP

- `10` (paper) Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning `papers/10_parallel_locomotion/`
- `L04` (lab) Lab: Quadruped (Go2/ANYmal) Parallel PPO in Isaac Lab / MJX `papers/10_parallel_locomotion/sim/`
- `E03` (extra) PoliFormer: Scaling On-Policy RL with Transformers Results in Masterful Navigators `extras/E03_poliformer/`
- `11` (paper) Domain Randomization & Actuator Modeling (Tobin 2017 + Hwangbo 2019) `papers/11_domain_rand_actuator/`
- `12` (paper) RMA: Rapid Motor Adaptation for Legged Robots `papers/12_rma/`
- `L05` (lab) Lab: Domain Randomization Sweep + Online Adaptation Eval `papers/12_rma/sim/`
- `13` (paper) Teacher-Student & Perceptive Quadruped Locomotion (Lee 2020 + Miki 2022) `papers/13_perceptive_locomotion/`
- `14` (paper) AMP: Adversarial Motion Priors for Stylized Physics-Based Control `papers/14_amp/`
- `L06` (lab) Lab: Rough-Terrain Quadruped Policy with Proprioceptive History `papers/14_amp/sim/`
- `E05` (extra) Robot Parkour Learning `extras/E05_robot_parkour/`

## Stage 5: Humanoid Locomotion
Next-token humanoid control, DeepMimic

- `15` (paper) Humanoid Locomotion as Next Token Prediction `papers/15_humanoid_next_token/`
- `16` (paper) DeepMimic: Example-Guided Deep RL of Physics-Based Character Skills `papers/16_deepmimic/`
- `L07` (lab) Lab: Unitree G1 / H1 Standing & Walking in MuJoCo / Isaac Lab `papers/16_deepmimic/sim/`

## Stage 6: Teleoperation & Imitation
ACT / ALOHA, UMI, phone and webcam teleop

- `17` (paper) Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA) `papers/17_act_aloha/`
- `18` (paper) Universal Manipulation Interface (UMI): In-The-Wild Robot Teaching `papers/18_umi/`
- `L08` (lab) Lab: Phone IMU/Touch + Webcam Teleop Capture -> LeRobot Dataset -> ACT `papers/18_umi/lab/`
- `E06` (extra) Robo-DM: Data Management for Large Robot Datasets `extras/E06_robo_dm/`
- `E07` (extra) D(R, O) Grasp: Unified Representation for Cross-Embodiment Dexterous Grasping `extras/E07_dro_grasp/`

## Stage 7: Real2Sim2Real
3D Gaussian Splatting, RialTo digital twins

- `19` (paper) 3D Gaussian Splatting for Real-Time Radiance Field Rendering `papers/19_gaussian_splatting/`
- `20` (paper) RialTo: Reconciling Reality through Simulation (Real-to-Sim-to-Real) `papers/20_rialto/`
- `L09` (lab) Lab: Phone Scene Capture -> MuJoCo Digital Twin -> RL Refinement `papers/20_rialto/sim/`

## Stage 8: Vision-Language Models
CLIP, SigLIP, LLaVA, PaliGemma

- `21` (paper) CLIP & SigLIP Contrastive Vision-Language Pretraining `papers/21_clip_siglip/`
- `22` (paper) LLaVA & PaliGemma Vision-Language Connectors `papers/22_llava_paligemma/`
- `L10` (lab) Lab: Minimal VLM Visual-Question & Spatial Grounding Probe `papers/22_llava_paligemma/lab/`
- `E04` (extra) Distilled Feature Fields Enable Few-Shot Language-Guided Manipulation (F3RM) `extras/E04_f3rm/`

## Stage 9: VLAs & Robot Foundation Models
RT-1/2, Octo, OpenVLA, pi0, FAST, pi0.5, GR00T N1

- `23` (paper) RT-1 & RT-2: Robotics Transformers & Web-to-Action Transfer `papers/23_rt1_rt2/`
- `24` (paper) Octo & OpenVLA: Open-Source Generalist Robot Policies `papers/24_octo_openvla/`
- `L11` (lab) Lab: Action Binning Tokenizer & OpenVLA Inference Probe `papers/24_octo_openvla/lab/`
- `E01` (extra) Open X-Embodiment: Robotic Learning Datasets and RT-X Models `extras/E01_open_x_embodiment/`
- `25` (paper) pi0 (Flow-Matching VLA) & FAST Action Tokenization `papers/25_pi0_fast/`
- `26` (paper) pi0.5 & GR00T N1: Open-World & Dual-System Humanoid VLAs `papers/26_pi05_groot/`
- `L12` (lab) Lab: Flow-Matching Action Expert + FAST DCT Compression Benchmark `papers/26_pi05_groot/lab/`
- `E08` (extra) Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning `extras/E08_reactive_diffusion_policy/`
- `L13` (lab) Capstone Lab: LoRA VLA Fine-Tune on Teleop Data OR Sim2Real Humanoid Eval `capstone/`
- `E09` (extra) Fabrica: Dual-Arm Assembly via Integrated Planning and Learning `extras/E09_fabrica/`

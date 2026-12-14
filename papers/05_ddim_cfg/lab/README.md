# Lab: 2D multimodal toy and Push-T sandbox

**Builds on**: Papers 04, 05 | **Runs on**: Mac

## Goal
Train a DDPM on a 2D dataset with several modes (spiral, two moons, 8 Gaussians), then sample with DDIM at 100, 20 and 5 steps and with classifier-free guidance on the mode label.

## Steps
1. Build the 2D datasets and plot ground truth.
2. Train the paper 04 model with `DDPMScheduler`.
3. Sample with full DDPM and with `ddim_step` at fewer steps; compare the scatter plots.
4. Train with condition dropout and sweep the guidance scale w in {0, 1, 2, 4}.

## Done when
- Sample plots for each step count and each w saved to `outputs/lab_05/`.
- DDIM with 20 steps keeps all modes; high w visibly shrinks diversity.

## Stretch
- Replace the toy data with Push-T action chunks (LeRobot `pusht` dataset).

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

# Lab: flow matching vs DDPM action head on Push-T

**Builds on**: Papers 06, 07 | **Runs on**: Mac or GPU

## Goal
Compare a DDPM head and a flow matching head on the same Push-T demonstrations using the paper 07 transformer denoiser.

## Steps
1. Load Push-T demos (LeRobot `pusht`), build observation and action-chunk windows.
2. Train the denoiser with the DDPM loss and with `cfm_loss`.
3. Evaluate success rate in the Push-T simulator for 100 episodes each.
4. Sweep inference steps: DDPM 100, DDIM 10, flow 10, flow 5.

## Done when
- Table of success rate vs number of inference steps for both heads.
- Flow matching at 5 to 10 steps is within a few points of DDPM at 100 steps (report what you actually measure).

## Stretch
- Add temporal ensembling or receding horizon execution and measure the effect.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

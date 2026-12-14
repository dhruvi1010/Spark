# Sim test: domain randomization sweep and online adaptation

**Builds on**: Papers 11, 12 | **Runs on**: GPU

## Goal
Measure how randomisation width affects a locomotion policy and whether the RMA adaptation module helps.

## Steps
1. Train a base policy with privileged environment parameters (paper 12 phase 1).
2. Train the adaptation module on policy rollouts (phase 2).
3. Evaluate on held-out friction, payload and motor strength grids with and without adaptation.
4. Sweep the randomisation range: none, narrow, wide.

## Done when
- Heatmap of success rate over friction by payload for each variant.
- A clear statement of the randomisation range where each policy fails.

## Stretch
- Add control latency randomisation and measure how much adaptation compensates.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

# Sim test: rough terrain and style rewards

**Builds on**: Papers 13, 14 | **Runs on**: GPU

## Goal
Train a quadruped on rough terrain with proprioceptive history, then add an AMP style reward from a short gait clip.

## Steps
1. Train a history-based student on a rough terrain curriculum.
2. Add the AMP discriminator and style reward using a trotting clip.
3. Compare gait smoothness, torque cost and success on stairs and slopes.

## Done when
- Video comparison with and without the style reward.
- Table: mean torque, foot slip and terrain level reached.

## Stretch
- Add a height-map branch and a learned gate, as in paper 13.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

# Sim test: humanoid standing and walking (Unitree G1 or H1)

**Builds on**: Papers 15, 16 | **Runs on**: GPU

## Goal
Get a humanoid to stand, then walk, in simulation, and track a reference motion with a DeepMimic style reward.

## Steps
1. Load the G1 or H1 model (MuJoCo Menagerie or Isaac Lab asset) into `assets/robots/`.
2. Train a standing policy, then velocity-command walking.
3. Retarget one short motion clip and train a tracking policy with RSI and early termination.
4. Perturb with random pushes and record recovery rate.

## Done when
- Video of walking and of the tracked motion.
- Push recovery rate versus push magnitude.

## Stretch
- Compare tracking with and without early termination.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

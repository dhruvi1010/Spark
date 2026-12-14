# Sim test: quadruped parallel PPO

**Builds on**: Papers 08, 10 | **Runs on**: GPU (RTX 4090)

## Goal
Train a quadruped (Unitree Go2 or ANYmal) to follow velocity commands with massively parallel PPO.

## Steps
1. Pick one stack to start: MuJoCo Playground / MJX, MJ Lab, or Isaac Lab. Install it on the 4090 box.
2. Train the stock locomotion task, record time to a stable walk.
3. Re-implement the reward terms and terrain curriculum from the paper as separate functions.
4. Run with 256, 1024 and 4096 environments and plot reward vs wall-clock.

## Done when
- Video of the policy walking on flat ground and on a slope.
- Plot showing how the number of environments changes training time.

## Stretch
- Compare the same task in two simulators and note the differences in contact behaviour.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

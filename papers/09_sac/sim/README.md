# Sim test: PPO and SAC on MuJoCo continuous control

**Builds on**: Papers 08, 09 | **Runs on**: Mac or GPU

## Goal
Reproduce learning curves for your PPO and SAC on Pendulum, HalfCheetah and Hopper, and compare with the CleanRL reference.

## Steps
1. Run CleanRL `ppo_continuous_action.py` and `sac_continuous_action.py` once to get reference curves.
2. Plug your PPO and SAC into the same gymnasium MuJoCo environments.
3. Plot return vs environment steps and vs wall-clock for 3 seeds each.

## Done when
- Your curves are within the CleanRL seed spread on Pendulum and HalfCheetah.
- Written note: where PPO wins (wall-clock, parallelism) and where SAC wins (sample efficiency).

## Stretch
- Add observation normalisation and measure its effect.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

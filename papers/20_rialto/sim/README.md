# Sim test: phone scan to MuJoCo twin to RL refinement

**Builds on**: Papers 19, 20 | **Runs on**: Mac and GPU

## Goal
Scan a small tabletop scene with your phone, build a MuJoCo digital twin, refine a policy with RL, and test under pose randomisation.

## Steps
1. Capture a phone video of the scene; reconstruct with Gaussian splatting or a mesh tool.
2. Create the twin: meshes, articulation, masses; save in `assets/scenes/`.
3. Train a behaviour cloning policy on a few demos, then refine with PPO in the twin.
4. Evaluate success under randomised object poses before and after refinement.

## Done when
- Rendered twin next to the real scene photo.
- Success rate before and after RL refinement.

## Stretch
- Distill the state-based policy into an image policy with rendered views.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

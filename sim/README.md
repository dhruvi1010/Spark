# sim/

Shared simulator helpers reused by the per-day tests in `days/dN/sim/<engine>/`.

- `mujoco/`: MuJoCo / MJX helpers (load model, rollout, render, video)
- `mjlab/`: MJ Lab helpers (GPU parallel envs on MuJoCo Warp)
- `isaac/`: Isaac Sim / Isaac Lab helpers (runs on the 4090 Ubuntu box)

Rule: write a helper here only once a second day needs it. Start inside the day folder.

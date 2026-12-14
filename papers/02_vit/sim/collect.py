"""Step 1: roll out the pendulum with random torques and save (state, action) sequences.

Output: outputs/02_vit/rollouts.npz with
    states  : (N, T, 2)  [qpos, qvel]
    actions : (N, T, 1)
"""
import numpy as np

from _common import SCENES, OUT


def rollout(model, data, T: int, rng) -> tuple[np.ndarray, np.ndarray]:
    # TODO: reset data, random initial angle, apply random torque each step,
    #       record [qpos, qvel] and ctrl for T steps
    raise NotImplementedError


def main(N: int = 256, T: int = 64, seed: int = 0):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(SCENES / "pendulum.xml"))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    # TODO: collect N rollouts, stack, np.savez(OUT / "rollouts.npz", states=..., actions=...)
    raise NotImplementedError


if __name__ == "__main__":
    main()

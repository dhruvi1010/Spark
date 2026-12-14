# Lab: phone and webcam teleop to dataset to ACT

**Builds on**: Papers 17, 18 | **Runs on**: Phone, webcam and Mac, then GPU

## Goal
Collect demonstrations with your phone and webcam, convert them to a LeRobot dataset, train ACT, and replay in simulation.

## Steps
1. Run `teleop/phone_server.py` and open the page on your phone over local Wi-Fi.
2. Run `teleop/webcam_recorder.py` to record episodes (frames plus commands).
3. Convert episodes to a LeRobot dataset; check with `teleop/replay.py`.
4. Train the paper 17 ACT policy on the dataset and run it in a MuJoCo task.
5. Measure success over 20 rollouts with randomised object poses.

## Done when
- Dataset of at least 30 episodes with synchronised frames and actions.
- ACT success rate in simulation, with a replay video.

## Stretch
- Use relative end-effector actions as in UMI and compare.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

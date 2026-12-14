# Paper 18: Universal Manipulation Interface (UMI)

**Authors**: Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, Shuran Song (RSS 2024)
**Paper**: [arXiv:2402.10329](https://arxiv.org/abs/2402.10329)
**Stage**: 6 | **Prereqs**: `07`, `17` | **Implement**: relative end-effector action representation, latency matching, data pipeline

---

## 1. The Historical Breaking Point (What Broke Before This?)

Teleoperation needs the real robot in the loop, which limits where and by whom data can be collected. Learning from human videos has a large embodiment gap. The result: small, lab-only datasets.

---

## 2. The Thought Experiment: "If I Were Inventing It"

Collect data with a **handheld gripper** that looks like the robot's gripper, with a wrist camera. If the camera, the gripper geometry and the action space match what the robot will see and do, the data transfers without a robot present. Then make the policy hardware agnostic by choosing the right action representation.

---

## 3. Key Ideas (Step-by-Step)

1. **Hardware**: 3D printed gripper with a GoPro, fisheye lens for wide view, side mirrors for stereo cues, and IMU. Poses recovered by visual-inertial SLAM, no motion capture.
2. **Observation**: wrist camera images only (and gripper width), no global scene camera and no robot proprioception, so the same policy can run on any arm.
3. **Actions**: relative end-effector trajectories. Predict the chunk of poses relative to the current pose, not absolute joint angles:
$$a_{t+i} = T_t^{-1}\,T_{t+i}\in SE(3)$$
4. **Inference-time latency matching**: align observation timestamps across sensors, and account for robot and gripper latency by predicting actions that start in the future.
5. **Policy**: Diffusion Policy (`07`) with CLIP-pretrained ViT image encoder.
6. **Deployment**: inverse kinematics plus a low-level controller on UR5 and Franka; zero-shot generalisation to new environments and objects with diverse data.

---

## 4. Tensor Contracts

```
wrist_images: (B, T_o, 3, H, W)   gripper_width: (B, T_o, 1)   pose_hist: (B, T_o, 9) relative 6D rotation + position
action chunk: (B, T_p, 10) = 3 pos + 6D rotation + gripper width, relative to current pose
```

---

## 5. What You Implement Here

`relative_actions(poses)` and its inverse (6D rotation representation, SE(3) algebra with unit tests), plus a latency compensation function that shifts action targets by measured delay. Lab (`lab/`): phone IMU/touch plus webcam teleop capture, convert to a LeRobot dataset, train ACT from `17`, replay in sim.

---

## 6. Robot Connection

Shows how to scale data collection without owning the robot. Your phone and webcam setup is a small version of the same idea.

---

## 7. Downstream Unlocks

`19` scene capture for digital twins, `20` RialTo, `24` Octo/OpenVLA data, `E06` Robo-DM data management.

---

## 8. Self-Check Questions

1. Why are relative actions robot-agnostic and absolute joint positions not?
2. Why 6D rotation instead of quaternions or Euler angles for learning?
3. What breaks if you ignore a 100 ms latency between camera and actuator?
4. Which information is lost by using only wrist cameras and what compensates?
5. Why does the gripper geometry match matter for visual transfer?

---

## Further Reading
- Chi et al. (2024). *Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots*.
- Zhou et al. (2019). *On the Continuity of Rotation Representations in Neural Networks*.
- Song et al. (2020) for the relevant visual-inertial odometry background (ORB-SLAM3).

# Capstone

**Builds on**: the whole course | **Runs on**: GPU and Mac

Pick one project and finish it end to end.

## Option A: LoRA fine-tune a VLA on your own teleop data
1. Collect a dataset with the phone and webcam setup (`papers/18_umi/lab/`).
2. LoRA fine-tune a small VLA or Diffusion Policy on it (papers 03, 07, 24, 25).
3. Evaluate success across perturbed object poses in simulation, with 20 or more rollouts per setting.

## Option B: Sim2Real style humanoid or quadruped evaluation
1. Take your best locomotion policy (papers 10 to 16).
2. Run disturbance recovery and terrain transfer tests with a domain randomization sweep.
3. Report success versus randomization range, with videos and plots.

## Done when
- A written report with the method, the numbers, and the failure cases.
- One reproducible command that regenerates the main plot.

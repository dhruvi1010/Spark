# Lab: VLM spatial grounding probe

**Builds on**: Papers 21, 22 | **Runs on**: GPU

## Goal
Test how well an open VLM answers spatial questions about simulated robot scenes.

## Steps
1. Render MuJoCo scenes with a few coloured objects and record ground-truth positions.
2. Ask a VLM (PaliGemma or a LLaVA model) questions like which object is left of the red cube.
3. Score answers against ground truth, split by question type (left/right, near/far, count).
4. Optionally LoRA fine-tune on rendered data and re-score.

## Done when
- Accuracy per question type, before and after fine-tuning if done.
- A short list of failure cases.

## Stretch
- Probe with different image resolutions and note the effect on accuracy.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

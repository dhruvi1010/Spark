# Lab: flow matching action expert and FAST compression

**Builds on**: Papers 25, 26 | **Runs on**: GPU

## Goal
Build a small flow matching action expert and benchmark FAST style action compression.

## Steps
1. Train a flow matching action expert on action chunks from your teleop or Push-T data.
2. Sample with 1, 5, 10 and 20 Euler steps and compare reconstruction error.
3. Implement DCT plus quantisation (FAST style) and measure tokens per chunk against plain per-step binning.
4. Report tokens per chunk and reconstruction error.

## Done when
- Plot of error vs Euler steps and of tokens vs error for each tokenizer.
- A latency budget for a 50 step chunk.

## Stretch
- Add the beta time sampler from pi0 and compare.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

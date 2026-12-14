# Lab: action binning and OpenVLA inference probe

**Builds on**: Papers 23, 24 | **Runs on**: GPU

## Goal
Implement the OpenVLA action tokenizer and measure its round-trip error and inference latency.

## Steps
1. Implement bin, unbin and the vocabulary-tail mapping; test round-trip error at most half a bin.
2. If the weights fit on the 4090, run OpenVLA on a few images and decode actions; otherwise use a small stand-in.
3. Measure latency per action and the effect of 4-bit quantisation.
4. Optionally LoRA fine-tune on your teleop data.

## Done when
- Round-trip error plot per action dimension.
- Latency table and the control rate it implies.

## Stretch
- Compare 256 bins with 64 and 1024 bins.

Write plots, videos and logs to `outputs/` (git-ignored). Put the code in `run.py` in this folder.

# Distilled Feature Fields Enable Few-Shot Language-Guided Manipulation (F3RM)

**Award**: CoRL 2023 Best Paper Award
**Authors**: Shen et al. (2023)
**Paper**: https://arxiv.org/abs/2308.07931

## Why it matters
Distills 2D CLIP features into a 3D feature field so that a robot can be told in language what to grasp, with about 10 demonstrations.

## Key mechanism
Fit a NeRF with extra heads that reproduce CLIP (and DINO) feature maps, then match query features and demonstration features to find grasp poses.

## Connection to this course
Connects CLIP (paper 21) and scene reconstruction (paper 19) to manipulation.

## What to do
Read the abstract, the method figure and the main results table. Write three sentences on what you would reuse in your own work.

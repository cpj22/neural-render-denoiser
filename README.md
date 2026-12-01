# Neural Render Denoiser

**Goal:** Can a small neural network, trained on our own rendered data, turn a 4-sample path-traced render into something close to a 512-sample render?

## What it Does
Blender Cycles generates noisy and high-sample reference renders, albedo and
normal buffers, and an OIDN comparison baseline. The rendering and packing
pipeline works; model training, evaluation, and the web demo are still to be built.

## Quick Start
Follow [SETUP.md](SETUP.md) to install dependencies and run a one-scene test:
`python blender/test_render.py --blender "path/to/blender"`.
The packed sample contains five `(H, W, 3)` arrays: `noisy`, `albedo`,
`normal`, `oidn`, and `clean`.

## Video Links
- Demo video: <!-- link -->
- Technical walkthrough: <!-- link -->

## Evaluation
<!-- Results tables (PSNR / SSIM / LPIPS vs. baselines and OIDN), ablations, figures. -->

## Individual Contributions
- **<your name>:** data generation pipeline (Blender), ...
- **<partner name>:** data loading, training, ...

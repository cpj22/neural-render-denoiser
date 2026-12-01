# Neural Render Denoiser

**Goal:** Can a small neural network, trained on our own rendered data, turn a 4-sample path-traced render into something close to a 512-sample render?

## What it Does
Blender Cycles generates noisy and high-sample reference renders, albedo and
normal buffers, and an OIDN comparison baseline. The rendering and packing
pipeline, PyTorch data loader, three denoiser architectures, and training loop
work. Final held-out evaluation and the web demo are still to be built.

## Quick Start
Follow [SETUP.md](SETUP.md) to install dependencies and run a one-scene test:
`python blender/test_render.py --blender "path/to/blender"`.
The packed sample contains five `(H, W, 3)` arrays: `noisy`, `albedo`,
`normal`, `oidn`, and `clean`.

## Training Data

The [data pipeline guide](docs/DATA_PIPELINE.md) covers reproducible scene splits,
aligned random crops and flips, HDR input preparation, and RGB-only or helper-buffer
inputs. Check a packed sample with `python -m src.dataset inspect --data data/test/npz`.
Run the data contract tests with `python -m unittest discover -s tests -v`.

## Models and Training

Train a plain CNN, U-Net, or U-Net with attention using the
[training guide](docs/TRAINING.md). The trainer supports helper-buffer and loss
ablations, augmentation, dropout, early stopping, learning-rate scheduling,
CSV learning curves, and reloadable best/last checkpoints. A full training
dataset and final evaluation are still needed; smoke tests are not model results.

```powershell
python -m src.train --data data/npz --manifest data/splits.json --out checkpoints/unet-v1 --architecture unet
```

## Video Links
- Demo video: <!-- link -->
- Technical walkthrough: <!-- link -->

## Evaluation
<!-- Results tables (PSNR / SSIM / LPIPS vs. baselines and OIDN), ablations, figures. -->

## Individual Contributions
- **<your name>:** data generation pipeline (Blender), ...
- **<partner name>:** data loading, training, ...

# Neural Render Denoiser

**Goal:** Can a small neural network, trained on our own rendered data, turn a 4-sample path-traced render into something close to a 512-sample render?

## What it Does
Blender Cycles generates noisy and high-sample reference renders, albedo and
normal buffers, and an OIDN comparison baseline. The rendering and packing
pipeline, PyTorch data loader, three denoiser architectures, and training loop
and evaluation reports work. Full dataset experiments and the web demo remain.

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

The [evaluation guide](docs/EVALUATION.md) covers PSNR, SSIM, and pretrained
LPIPS comparisons against noisy input, Gaussian blur, and OIDN, plus per-scene
tables, timing, and worst-case crops. Compare multiple checkpoints in one run.

```powershell
python -m src.evaluate --data data/npz --manifest data/splits.json --checkpoint unet=checkpoints/unet-v1/best.pt --out reports/unet-test
```

The evaluation pipeline has been smoke-tested. Final results on a representative
held-out dataset have not yet been produced; smoke-test scores are not final results.

## Individual Contributions
- **<your name>:** data generation pipeline (Blender), ...
- **<partner name>:** data loading, training, ...

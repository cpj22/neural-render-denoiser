# Neural Render Denoiser

**Goal:** Can a small neural network, trained on our own rendered data, turn a 4-sample path-traced render into something close to a 512-sample render?

## What it Does
Blender Cycles generates noisy and high-sample reference renders, albedo and
normal buffers, and an OIDN comparison baseline. The rendering and packing
pipeline, PyTorch data loader, three denoiser architectures, and training loop
and evaluation reports work. Two GPU training iterations are complete;
the web demo is being handled separately.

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

See [the initial experiment results](results/production-v1/README.md): 500
procedural scenes split 400/50/50, with all three models trained on the GPU.
The validation-selected U-Net achieved 36.803 dB mean test PSNR versus 31.249
dB for noisy input, across 50 held-out scenes. OIDN remained stronger at
40.761 dB. The report includes all three metrics, learning curves, failure
examples, settings, and limits. These are one-seed synthetic-scene results,
not a claim of generalization to arbitrary rendering workloads.

## V2 Dataset Iteration

The [v2 experiment](results/production-v2/README.md) used 1,202 valid partner-supplied
256x256 scenes (one corrupt file excluded), split 962/120/120. A fresh U-Net was
trained with the v1 model settings. Both saved iterations were then evaluated on
the same 120 new held-out images: mean PSNR increased from 38.284 to 38.471 dB,
SSIM from 0.9502 to 0.9523, and LPIPS decreased from 0.0459 to 0.0393.
This is a modest measured improvement, not a controlled claim that dataset size
alone caused it. The linked report records settings, exclusions, paired changes,
limitations, and comparison images. The incomplete archive was not treated as a
4,000-scene dataset.

## Individual Contributions
- **<your name>:** data generation pipeline (Blender), ...
- **<partner name>:** data loading, training, ...

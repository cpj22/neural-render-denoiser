# Setup

## Install

Install Blender 4.5 LTS from https://www.blender.org/download/ and Python 3.10+.
The portable Windows ZIP works too: extract it and keep the path to `blender.exe`.
From the repository folder, create a Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy OpenEXR pillow
```

These three packages are sufficient for rendering and packing. Install
PyTorch for training; `requirements.txt` also includes evaluation and demo dependencies.

## First test (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe blender/test_render.py --blender "C:\path\to\blender.exe"
```

Replace the example Blender path. If Blender is on PATH, omit `--blender`.
On macOS/Linux, use `.venv/bin/python`; the usual macOS Blender executable is
`/Applications/Blender.app/Contents/MacOS/Blender`.

The test renders one 64 x 64 scene with 4 noisy samples and 64 reference samples.
It saves five EXRs in `data/test/raw` and packs them into
`data/test/npz/scene00000.npz`. Open `data/test/npz/scene00000_preview.png`:
columns are noisy, albedo, normals, OIDN, and clean reference.
The 64-sample reference tests the pipeline; use 512 samples for the dataset.
Completed scenes are skipped on reruns. Remove the previous test scene files
if you want to regenerate them.

## Generate a dataset

Start with a small batch and measure its runtime before choosing a full size:

```powershell
& "C:\path\to\blender.exe" -b --factory-startup --python-exit-code 1 -P blender/render_dataset.py -- --out data/raw --num 20 --res 256 --noisy-spp 4 --clean-spp 512
.\.venv\Scripts\python.exe blender/extract_passes.py --raw data/raw --out data/npz --preview 8
```

Use `--start 20 --num 20` for the next 20 scenes. GPU selection is automatic
with CPU fallback; the render log reports the device selected.
Data and generated GPU cache files are excluded from Git.

## Load data for training

Install PyTorch in your Python environment (`python -m pip install torch`).
Then run `python -m src.dataset inspect --data data/test/npz` to check the
rendered sample. See [the data pipeline guide](docs/DATA_PIPELINE.md) for
scene splits, training-loader examples, input formats, and tests.

## Train a model

After generating enough scenes and creating a split manifest, run:

```powershell
python -m src.train --data data/npz --manifest data/splits.json --out checkpoints/unet-v1
```

See [the training guide](docs/TRAINING.md) for device setup, all three model
architectures, ablations, saved checkpoints, and verification commands.

## Evaluate a model

Install metric dependencies with `python -m pip install scipy scikit-image pillow lpips`.
After model selection on validation, run:

```powershell
python -m src.evaluate --data data/npz --manifest data/splits.json --checkpoint unet=checkpoints/unet-v1/best.pt --out reports/unet-test
```

The first LPIPS run downloads pretrained weights into `data/metric-cache/`.
See [the evaluation guide](docs/EVALUATION.md) for metric definitions,
multi-model comparisons, report files, and offline options.

## Verified render smoke test

A one-scene test completed on Windows with Blender 4.5.17 LTS and an NVIDIA
RTX 4070 Ti SUPER (OptiX). All five packed arrays had shape `(64, 64, 3)`
and finite values. Tonemapped PSNR against the 64-sample reference was
28.88 dB for noisy input and 36.45 dB for OIDN. This is a pipeline sanity
check on one scene, not a trained-model evaluation.

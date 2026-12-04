# Neural Render Denoiser

A small neural network that removes the grain from fast, low-sample path-traced
renders. We generate our own training data in Blender Cycles, train CNN and U-Net
denoisers in PyTorch, and compare them with Blender's production denoiser (Intel OIDN).

## What it Does
Path tracers such as Blender Cycles build an image by averaging random light paths, so a
fast render with only 4 samples per pixel is grainy, while a clean 512-sample render takes
over 100 times more work. This project asks how close a small, from-scratch neural
network can get to the clean image from the grainy one. A Blender script generates
thousands of random scenes, each rendered as a noisy image, a clean reference, and
noise-free albedo and surface-normal "hint" images. We train and compare a plain CNN, a
U-Net and an attention U-Net on these pairs, evaluate them on held-out scenes with PSNR,
SSIM and LPIPS against a Gaussian blur and Blender's OIDN, and show the result in a web demo
that puts the noisy input, our output, OIDN and the reference side by side.

![Web demo](docs/demo-screenshot.png)

## Quick Start
Full instructions are in [SETUP.md](SETUP.md). With Python 3.10+:

```bash
pip install -r requirements.txt
python -m app.app --checkpoint models/unet-v2/best.pt --data data/samples
```

Open http://127.0.0.1:7860 to run the trained model on the included test scenes.
To regenerate data, train, or evaluate, see [data/README.md](data/README.md),
[docs/TRAINING.md](docs/TRAINING.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

## Video Links
- [Demo video](videos/demo.mp4)
- [Technical walkthrough](videos/technical-walkthrough.webm)

## Evaluation
All scores compare against the 512-sample reference on scenes never seen in training.
PSNR and SSIM: higher is better. LPIPS (perceptual difference): lower is better.

**Iteration 2 (final): 120 held-out 256x256 test scenes.** The v1 and v2 U-Nets are evaluated
on the same images ([full report](results/production-v2/README.md)).

| Method | PSNR (dB) | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| Noisy input (4 spp) | 31.67 | 0.842 | 0.310 |
| Gaussian blur | 37.50 | 0.961 | 0.122 |
| U-Net v1 (500 scenes) | 38.28 | 0.950 | 0.046 |
| **U-Net v2 (1,202 scenes)** | **38.47** | **0.952** | **0.039** |
| Blender OIDN | 43.23 | 0.990 | 0.020 |

**Iteration 1: architecture comparison, 50 held-out 128x128 scenes**
([full report](results/production-v1/README.md)).

| Model | PSNR (dB) | SSIM | LPIPS | Inference (ms) |
| --- | ---: | ---: | ---: | ---: |
| Plain CNN | 36.43 | 0.948 | 0.045 | 0.75 |
| **U-Net** | **36.80** | **0.951** | **0.034** | 1.85 |
| Attention U-Net | 36.41 | 0.947 | 0.048 | 2.87 |

Findings:
- The U-Net improves PSNR over the noisy input on every test scene (+5.6 dB on average in v1)
  and beats Gaussian blur on PSNR and LPIPS, though blur keeps slightly higher SSIM.
- The U-Net outperformed the attention U-Net while running faster, so it is the final model.
- More training data (v1 to v2) gave a modest gain: +0.19 dB PSNR (better on 85 of 120 scenes)
  and 14% lower LPIPS.
- OIDN, trained by Intel on far more data, remains clearly stronger.
- Failure cases are glossy, reflective and finely textured surfaces with rare bright samples,
  where the network leaves colored speckles:

![Failure case](results/production-v2/comparison/previews/scene00051.png)

## Individual Contributions
- Conlon Jacobs: project setup and repository structure; Blender data-generation
  pipeline (procedural scene generator, rendering, and packing scripts); rendered the
  v2 training dataset; Gradio web demo; README, data and model documentation; demo video.
- Kevin Benitez: responsible for the ML pipeline and experiment workflow, with
  AI assistance documented in [ATTRIBUTION.md](ATTRIBUTION.md): scene-level data
  splits, aligned crops/augmentation and HDR input preparation; CNN, U-Net and
  attention U-Net models; training, checkpointing and evaluation against baselines;
  v1 dataset generation and GPU experiments; v2 training on the valid partner-supplied
  scenes and the common-test v1/v2 comparison; automated tests, results tables,
  learning curves, error-analysis examples and reproduction instructions.
  Technical walkthrough video: recorded and included above.

# Evaluation and error analysis

The evaluator compares noisy RGB, a Gaussian-filter baseline, Blender's
precomputed OIDN output, and any number of trained checkpoints on exactly the
same selected scenes. It writes per-scene scores, summary tables, provenance,
and labeled worst-case images. It does not train or tune a model.

## Install

Use the same Python environment as training:

```powershell
python -m pip install scipy scikit-image pillow lpips
```

LPIPS depends on torchvision. Its torch/torchvision builds must match your
CPU or CUDA installation; use the official PyTorch installation selector if
installing GPU support. The first LPIPS run downloads a pretrained backbone
to the ignored `data/metric-cache/` directory. AlexNet uses about 233 MB of
downloaded backbone weights. Later runs can reuse the cache offline.

## Evaluate a model

From the repository root, after training and selecting a model on validation:

```powershell
python -m src.evaluate --data data/npz --manifest data/splits.json --checkpoint unet=checkpoints/unet-v1/best.pt --out reports/unet-test
```

The default split is `test`. Use `--split val` when selecting an architecture,
Gaussian sigma, or hyperparameters, and reserve the test set for final reporting.
The evaluator rejects checkpoints whose adjacent `splits.json` does not match
the supplied train/validation/test scene membership. Keep the entire training
run folder with each checkpoint. The checks guard against accidental split
changes, not a deliberately rewritten manifest. Training manifests freeze file
names, not historical file contents; preserve original data across experiments.

Compare multiple models with repeated labeled arguments:

```powershell
python -m src.evaluate --data data/npz --manifest data/splits.json --checkpoint cnn=checkpoints/cnn-v1/best.pt --checkpoint unet=checkpoints/unet-v1/best.pt --checkpoint attention=checkpoints/attention-v1/best.pt --out reports/architecture-test
```

Checkpoint labels must be unique letters/digits/underscores/hyphens. Input
channels are restored from each checkpoint, so RGB-only and helper-buffer
models can appear in the same report. Noisy, Gaussian, and OIDN are always
included. Omit all `--checkpoint` arguments for a baselines-only report.
The Gaussian filter runs on linear RGB, with sigma 1 by default, reflect
boundaries, truncate 3, and no color-channel mixing. Use `--sigma` to change it.

### Comparing dataset iterations on a common test set

When v1 and v2 were trained on different scene lists, their split manifests
cannot be identical. Use `--external-test` with a fixed common `--split test`
manifest to compare saved checkpoints on exactly the same images. The default
strict matching remains unchanged. External-test mode still requires every
checkpoint's adjacent training manifest and rejects any selected test scene
name that occurs in that checkpoint's training or validation groups. It is
for evaluation only and cannot be used to compare validation splits.

This check uses scene filenames as identifiers. It does not detect renamed
duplicates or different views of the same underlying scene. Verify provenance
and scene grouping separately, and retain data hashes. Do not compare v1's
old 128x128 scores directly with v2 scores on different 256x256 scenes as
evidence of improvement; rerun both frozen models on the same held-out set.

## Metrics and their exact meaning

For every method and the reference, negative radiance is clamped to zero,
then a fixed transform is applied: `(x / (1 + x)) ** (1 / 2.2)`. Metrics use
these float RGB values in [0,1], before converting previews to 8-bit. There
is no fitted exposure, image resizing, random crop, or per-method normalization.
Scores are display-space scores, not linear-HDR or physically calibrated errors.

| Metric | Direction | Definition |
| --- | --- | --- |
| PSNR | Higher is better | RGB MSE with data range 1; capped at 120 dB for near/exact matches |
| SSIM | Higher is better | scikit-image RGB SSIM, data range 1, 7x7 box windows, sample covariance |
| LPIPS | Lower is better | Pretrained calibrated LPIPS v0.1, AlexNet by default, RGB scaled to [-1,1] |

SSIM needs images at least 7x7. This implementation requires at least 64x64
for LPIPS, without silently resizing smaller images. `--lpips-net squeeze`
selects the alternative supported backbone; report its name and do not mix
backbones within a comparison. LPIPS download/import errors fail the run;
random weights are never substituted. For an explicit offline/two-metric run,
use `--skip-lpips`: JSON records null, CSV leaves the field blank, and the
report says it was not measured. It is not a three-metric result.

The evaluation transform and SSIM conventions differ from the optional
training SSIM loss. The render packing script's quick PSNR check also uses
8-bit previews; do not treat its rounded values as identical to evaluation.

The summary reports the arithmetic mean and population standard deviation
of per-scene scores, giving each scene equal weight. It does not pool every
pixel into one MSE, and its standard deviations are not confidence intervals.
A one-scene set has zero standard deviation and provides no estimate of
generalization. Quality metrics can disagree; do not claim that a method wins
overall based on a single score.

Implementation references: [scikit-image metrics](https://scikit-image.org/docs/stable/api/skimage.metrics.html)
and [LPIPS usage and version conventions](https://github.com/richzhang/PerceptualSimilarity).

## Output files

The output directory must be new. Existing reports are never overwritten.
Use `reports/` for generated runs; it is ignored by Git so smoke-test numbers
and bulky previews do not accidentally become final project results.

| File | Contents |
| --- | --- |
| `per_scene.csv` | One row per scene/method, PSNR, SSIM, LPIPS, and available timing |
| `summary.csv` | Scene count, mean and population standard deviation for each method |
| `summary.json` | Same summaries, options, versions, device, checkpoint hashes and configs, input hashes |
| `splits.json` | Copy of the supplied split manifest |
| `report.md` | Readable comparison table and embedded worst-case images |
| `worst_cases.json` | Selected scene IDs, ranking method, preview paths, crop coordinates |
| `previews/*.png` | Labeled full frames, enlarged crops, and an absolute-error map |

The preview selector keeps at most five scenes by default (`--previews 5`).
It ranks the last supplied model by lowest PSNR; for baselines-only runs,
it ranks OIDN. Within each chosen image, the crop is the 32x32 region with
largest mean absolute display-space error (or the whole smaller image).
All methods show the identical crop. The grayscale error map is the channel
mean absolute error for the ranking method, multiplied by 4 for visibility.
Use these examples to write a human explanation of reflections, textures,
dark areas, or other failure modes. Crop selection does not diagnose causes.

Model timing measures one forward pass per scene after one warmup, with
CUDA/MPS synchronization when appropriate. It excludes input transfer,
loading, metrics, and display conversion. Gaussian timing measures CPU
filtering. OIDN and noisy images are loaded from the dataset, so they have no
measured denoising latency. One warmed sample per scene is a sanity timing,
not a defensible real-time benchmark or an end-to-end rendering comparison.

## Verification and current limits

```powershell
python -m unittest discover -s tests -v
```

Automated tests use synthetic fixtures and a fake LPIPS adapter to check
normalization without network downloads. They check identity/known PSNR,
SSIM behavior, HDR preprocessing, spatial-only Gaussian filtering, reference
isolation, split mismatch rejection, checkpoint input channels, CSV/JSON
output, and preview generation. The pretrained LPIPS path was additionally
exercised on the actual tiny Blender smoke dataset and the three-epoch
attention checkpoint on CPU, writing `reports/evaluation-smoke/` locally.
That report uses one held-out scene and a 64-sample reference; it verifies
the implementation and is not the final project evaluation. The subsequent
[production-v1 experiment](../results/production-v1/README.md) evaluated all
three models on 50 held-out scenes using CUDA. MPS remains untested.

For submission, train on a sufficient dataset, freeze the final setup, and
evaluate a representative held-out set with the intended 512-sample reference.
Copy selected genuine results and figures into your write-up intentionally.
Different out-of-distribution split protocols, statistical significance tests,
and tiled inference for very large frames are not implemented here.

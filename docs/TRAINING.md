# Models and training

`src/model.py` implements three small residual denoisers. `src/train.py`
trains them on the scene splits from the data pipeline.

| Architecture flag | Design |
| --- | --- |
| `cnn` | Six 3x3 convolution layers at one resolution, plus an RGB output head |
| `unet` | Two downsampling stages, a bottleneck, and two skip-connected decoding stages |
| `attention_unet` | The same U-Net with four-head self-attention at the bottleneck |

Attention pools to at most 8x8 tokens and interpolates its residual back to
the bottleneck size, limiting attention memory for larger frames. All models
use GELU activations, configurable dropout, and a zero-initialized output
head. They initially return the noisy input and learn a correction in log1p
radiance space. Both 3-channel RGB and 9-channel helper-buffer inputs work.
Outputs have three channels at the original resolution, including odd image
sizes. Images and training patches must be at least 4x4.

## Install and prepare data

Activate your Python environment or use its Python executable in every command.
Install NumPy and PyTorch (`python -m pip install numpy torch`). For NVIDIA GPU
training, use the installation selector at https://pytorch.org/get-started/locally/
to install a CUDA-enabled build compatible with your system. The verification
environment used here has CPU-only PyTorch; rendering with OptiX does not mean
that PyTorch has CUDA enabled.

Render and pack a dataset as described in `SETUP.md`. Create a split manifest:

```powershell
python -m src.dataset split --data data/npz --output data/splits.json --seed 42
```

At least three independent scenes are required. Three scenes only test the
pipeline; useful training requires many more scenes and a representative
held-out set. Default training crops are 128x128, so render at least that size.

## Train

Run from the repository root:

```powershell
python -m src.train --data data/npz --manifest data/splits.json --out checkpoints/unet-v1 --architecture unet --epochs 50
```

The default device is CUDA if available, otherwise Apple MPS, otherwise CPU.
Use `--device cpu`, `--device cuda`, or `--device mps` to select explicitly;
an unavailable requested accelerator gives an error. The startup log and
saved config record the actual device. Initial smoke tests ran on CPU;
[production-v1](../results/production-v1/README.md) subsequently exercised all
three models on an RTX 4070 Ti SUPER with CUDA. MPS remains untested.

Important options:

| Flag | Default | Purpose |
| --- | --- | --- |
| `--batch-size` | 8 | Number of training crops per batch |
| `--patch-size` | 128 | Square random training crop size |
| `--patches-per-scene` | 8 | Random crop draws per scene each epoch |
| `--width` | 32 | First convolution feature width |
| `--lr` | 0.001 | Initial AdamW learning rate |
| `--weight-decay` | 0.0001 | AdamW regularization |
| `--dropout` | 0.1 | Dropout2d probability |
| `--patience` | 10 | Epochs without meaningful validation improvement before stopping |
| `--min-delta` | 0.00001 | Required cumulative improvement for resetting early-stop patience |
| `--workers` | 0 | Loader processes; 0 is simplest on Windows |
| `--cache-data` | off | Keep decoded float32 samples in RAM; requires workers=0 |
| `--seed` | 42 | Model initialization and sampling seed |
| `--rgb-only` | off | Remove albedo and normal features |
| `--no-augment` | off | Disable random flips (random crops remain) |
| `--loss` | `l1` | `l1` or `l1_ssim` |
| `--ssim-weight` | 0.2 | SSIM term weight in the combined loss |

Training uses AdamW, gradient clipping at norm 1, and a ReduceLROnPlateau
scheduler that halves learning rate after validation stalls. Validation uses
full scenes, batch size 1, no augmentation, and no gradients. Test files are
checked for split membership but their pixels are never loaded by training.
Hyperparameters and checkpoints are selected on validation only.

For larger compressed NPZ datasets, `--cache-data` avoids decompressing the
same file for each random crop. It caches original arrays, not sampled crops,
so crops and flips still change during training. All five passes are retained
as float32: budget about `scenes * H * W * 3 * 5 * 4` bytes for train plus
validation. The 1,202-scene v2 experiment needs about 4.3 GB for its 1,082
train/validation scenes. Use only when sufficient RAM is available. Multiple
workers are disallowed with this option to avoid copying the cache.

L1 is the mean absolute error in log1p radiance. The optional combined loss
adds `ssim_weight * (1 - SSIM)` after Reinhard tone mapping to [0,1] (without
gamma). SSIM uses valid 7x7 box windows. This exact loss definition should be
reported in the write-up; it is not the final PSNR/SSIM/LPIPS evaluation suite.
Do not compare the magnitudes of L1 and combined loss as if they were the same
metric. Compare architectures and ablations with a common final metric later.

## Saved runs

Each run must use a new output directory. Existing runs are never overwritten.
Keep runs under `checkpoints/` to avoid uploading weights and temporary artifacts.

| File | Contents |
| --- | --- |
| `config.json` | CLI options, actual device, PyTorch version, parameter count |
| `splits.json` | Copy of the exact scene membership used |
| `history.csv` | Epoch, mean train/validation loss, learning rate used, duration |
| `best.pt` | Model with the lowest validation loss, architecture config, optimizer/scheduler state |
| `last.pt` | Last completed epoch's model and optimizer/scheduler state |
| `summary.json` | Best epoch/loss, epochs completed, early-stop flag |

The best checkpoint always uses the lowest observed validation loss; early
stopping separately tracks improvements of at least `min_delta`.
CSV rows are flushed each epoch, and checkpoints use a temporary file plus
replacement to reduce incomplete-save risk. If interrupted, completed
checkpoints remain available. Automatic training resume is not implemented;
optimizer state is saved for inspection or a future resume feature, and RNG/
loader state is not sufficient for exact continuation. Start a new run to retrain.

Seeds make controlled CPU reruns repeatable with the same settings and data.
Bitwise reproducibility across hardware, PyTorch versions, or GPU kernels is
not guaranteed. The manifest freezes names, not file contents: retain the same
NPZ files when comparing runs.

## Load a trained model

```python
import torch
from src.model import load_model

model = load_model("checkpoints/unet-v1/best.pt", device="cpu")
# batch comes from DenoisingDataset using the same helper-buffer setting.
with torch.inference_mode():
    predicted_log_rgb = model(batch["input"])
    predicted_linear_rgb = torch.expm1(predicted_log_rgb.clamp_min(0))
```

`load_model` restores architecture settings, weights, and evaluation mode.
Input preparation must match the training pipeline. Move the input batch to
the model's device if using an accelerator. Keep original linear references
for later evaluation, and tone map only for display or a specified metric.

## Suggested experiments

Use the same split manifest, seed, crop settings, and training budget for
architecture comparisons. Change `--architecture` between `cnn`, `unet`, and
`attention_unet`, giving each run a different output directory. Then change
one option at a time for RGB-only, loss, and augmentation ablations. For
learning-rate tuning, try e.g. `--lr 0.0003`, `0.001`, and `0.003`, and select
on validation. Use enough seeds to investigate whether small differences are
sampling noise. Evaluate the test set only after selecting the final setup.

## Verification

```powershell
python -m unittest discover -s tests -v
```

Tests cover all architectures and channel counts, odd output sizes, finite
gradients (including attention), loss behavior, learning on a tiny controlled
fixture, early stopping, best-checkpoint selection/reloading, and avoiding
test pixels. Synthetic fixtures check mechanics, not denoising quality.
Final dataset training and quantitative held-out experiments remain separate
work. The implemented [evaluation pipeline](EVALUATION.md) produces the
comparison tables and figures after training.

An additional Windows CPU smoke run used three actual 64x64 Blender scenes
(4 noisy samples, 64 reference samples), split into one scene per set. The
attention U-Net ran three epochs with L1+SSIM loss and two loader workers,
saving config, history, and reloadable checkpoints under ignored
`checkpoints/training-smoke-attention/`. This only verifies the end-to-end
pipeline: one training scene and one validation scene do not establish
generalization or quality. The lowest validation loss was at epoch 1, and
the saved best checkpoint selected that epoch.

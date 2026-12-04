# Models

## `unet-v2/`: final model
- `best.pt`: U-Net denoiser (119k parameters), the checkpoint with the lowest
  validation loss from the v2 training run.
- `config.json`: the exact training settings.
- `splits.json`: which scenes were used for training, validation and testing.

Inputs: noisy render + albedo + normal (9 channels). Output: denoised image.
Architecture code is in [`src/model.py`](../src/model.py); `load_model()` in that
file loads a checkpoint. Results for this model are in
[`results/production-v2/`](../results/production-v2/README.md).

Run the web demo on the included samples:
```bash
python -m app.app --checkpoint models/unet-v2/best.pt --data data/samples
```

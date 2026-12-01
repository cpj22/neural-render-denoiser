# Training data pipeline

This section is implemented in `src/dataset.py`. It loads the five-array NPZ
files produced by `blender/extract_passes.py`. It does not require Blender or
OpenEXR at training time, only NumPy and PyTorch.

## Try it

From the repository root, after installing `numpy` and `torch` in your environment:

```powershell
python -m src.dataset inspect --data data/test/npz
python -m unittest discover -s tests -v
```

The first command validates every sample and shows the first batch's shapes.
It works with the one-scene render test. For a real dataset with at least
three independently generated scenes, freeze scene membership before training:

```powershell
python -m src.dataset split --data data/npz --output data/splits.json --seed 42
python -m src.dataset inspect --data data/npz --manifest data/splits.json --split val
```

Membership is approximately 80/10/10, with at least one scene per set. Every
patch from a scene stays in that scene's split. The manifest refuses overwrites;
newly rendered scenes do not silently change existing experiments. Keep the
manifest with your experiment records and give your partner the same copy
(the `data/` folder is ignored by Git). To intentionally use a larger dataset,
write a new manifest and treat it as a new experiment. Future multiple views
of a shared scene must be grouped before splitting; the current renderer makes
an independent randomized scene for each index.

## Use from training code

```python
from src.dataset import DenoisingDataset, make_loader, read_splits

def main():
    splits = read_splits("data/npz", "data/splits.json")
    train = DenoisingDataset(
        splits["train"], training=True, patch_size=128,
        augment=True, use_aux=True, patches_per_scene=16,
    )
    val = DenoisingDataset(splits["val"])
    train_loader = make_loader(train, batch_size=8, seed=42)
    val_loader = make_loader(val, batch_size=1)
    batch = next(iter(train_loader))
    print(batch["input"].shape, batch["target"].shape)

if __name__ == "__main__":
    main()
```

This example needs images at least 128 x 128. Use `patch_size=32` for the
64 x 64 smoke test. Repeated training samples select new random crops; this
does not create new independent scenes. Validation/test use full frames by
default, without augmentation. If given a patch size, they use a fixed center
crop. Full-frame batches larger than one require equal image dimensions.

## Batch contract

| Key | Shape per batch | Meaning |
| --- | --- | --- |
| `scene` | list of names | Source scene identifiers |
| `input` | B x 9 x H x W (or 3 channels) | Compressed noisy RGB, then albedo, then signed normals |
| `target` | B x 3 x H x W | Compressed clean reference |
| `noisy`, `clean`, `oidn` | B x 3 x H x W | Original linear HDR values |
| `albedo`, `normal` | B x 3 x H x W | Original helper values |

All pixel tensors are float32. RGB compression is `log1p(max(rgb, 0))` for
the model input and target only. Convert a model prediction back to linear
RGB with `torch.expm1(prediction.clamp_min(0))` before linear-space evaluation.
No per-image normalization or 8-bit conversion is applied, and HDR values
above 1 are preserved. Negative rendering artifacts are clamped only in the
compressed tensors. Never log-transform signed normals.

Set `use_aux=False` for the RGB-only ablation. Neither clean references nor
OIDN output enters the model input. Crops and horizontal/vertical flips apply
to all five passes together. Normal component values keep their original
coordinate frame; augmentation reindexes pixels rather than simulating a
rotated camera. No color permutation or vector rotation is performed.

## Reproducibility and errors

Use the same split manifest, loader seed, worker count, and options to repeat
a sampling sequence. Create fresh loaders for each experiment. With the
default `num_workers=0`, loader creation seeds the process's PyTorch RNG;
create the training loader after model initialization and evaluation loaders.
For Windows workers, keep loader iteration inside an `if __name__ == "__main__"`
guard. Validation/test forbid repeated scenes and augmentation.

Missing arrays, non-float images, inconsistent dimensions, NaN/infinity,
oversized crops, missing files, and duplicate split membership fail with an
explanation. Invalid samples are not silently skipped. The inspect command
loads every selected scene, so run it before a long experiment.

The tests use small synthetic fixtures to check split leakage, aligned random
transforms, HDR/signed-normal handling, reproducible sampling, and bad data.
Synthetic fixtures are not included in training or reported as model results.

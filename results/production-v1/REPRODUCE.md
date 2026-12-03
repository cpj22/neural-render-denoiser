# Reproduce production-v1

Run these commands from the repository root in a Python environment with
compatible CUDA-enabled PyTorch/torchvision and the project requirements.
`environment.txt` records the packages actually used. The original Blender
version was 4.5.17 LTS. Replace `blender` with your executable path if needed.
Training and report output directories must not already exist.

## Dataset

```powershell
blender -b --factory-startup --python-exit-code 1 -P blender/render_dataset.py -- --out data/production-v1/raw --start 10000 --num 500 --res 128 --noisy-spp 4 --clean-spp 512
python blender/extract_passes.py --raw data/production-v1/raw --out data/production-v1/npz --preview 12
python -m src.dataset split --data data/production-v1/npz --output data/production-v1/splits.json --seed 42
python -m src.dataset inspect --data data/production-v1/npz
```

Alternatively, unpack the shared dataset ZIP into `data/production-v1/`.
It contains `npz/` and `splits.json`, plus protocol and fingerprint files.
Use the supplied splits instead of generating new membership. Procedural
scene construction is seeded, but rendered pixels can vary between Blender
versions and rendering backends. For exact data reuse, use the shared NPZ files.

## Training

The three commands used the same settings apart from architecture:

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
foreach ($architecture in @('cnn', 'unet', 'attention_unet')) {
    python -m src.train --data data/production-v1/npz --manifest data/production-v1/splits.json --out "checkpoints/production-v1/$architecture" --architecture $architecture --epochs 30 --patience 8 --width 16 --patch-size 64 --patches-per-scene 4 --batch-size 16 --lr 0.001 --dropout 0.1 --loss l1 --seed 42 --workers 0 --device cuda
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
}
```

The lowest validation L1 checkpoint is saved separately for each architecture.
The preferred architecture is the lowest validation L1 among those checkpoints.
The test set was not used for training, scheduling, early stopping, or selection.
One seed and the same epoch budget do not guarantee fully optimized architectures.

## Validation and final test comparison

```powershell
foreach ($split in @('val', 'test')) {
    python -m src.evaluate --data data/production-v1/npz --manifest data/production-v1/splits.json --split $split --checkpoint cnn=checkpoints/production-v1/cnn/best.pt --checkpoint unet=checkpoints/production-v1/unet/best.pt --checkpoint attention_unet=checkpoints/production-v1/attention_unet/best.pt --out "reports/production-v1-$split" --device cuda --previews 5
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
}
```

The Gaussian sigma remained 1.0. LPIPS used pretrained AlexNet v0.1. Reports
record precise transforms, versions, data hashes, and checkpoint hashes. The
portable model ZIP contains inference-only checkpoints (optimizer state removed)
with the same weights; its file hashes therefore differ from the original full
training checkpoints recorded in these reports. Each portable model retains its
adjacent split manifest for evaluation with the same data.

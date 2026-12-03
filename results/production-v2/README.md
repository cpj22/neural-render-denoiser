# V2: additional partner-rendered scenes

## Dataset and experiment

Used 1,202 validated 256x256 scenes supplied by the project partner. The archive
contains 1,203 NPZ entries; scene01202.npz is corrupt and was excluded. This run
does not claim to use 4,000 scenes. Split seed 42 produces 962 training, 120
validation, and 120 test scenes. The partner's noisy/reference sample counts
were not supplied and remain unverified.

Trained a fresh U-Net on CUDA for 30 epochs, using the same model width, patch
size, learning rate, loss, dropout, augmentation, and batch size as v1. The best
checkpoint was selected by validation L1. RAM caching changed loading speed,
not the sampled transforms or objective. More scenes also mean more optimizer
updates per epoch; this is an iteration comparison, not a controlled data-size ablation.

## Fair v1 versus v2 comparison

Both frozen U-Nets were evaluated on exactly the same 120 new, 256x256 test
images. Selected test scene IDs occur in neither model's training or validation
manifest. V1's old 50-scene/128x128 scores are not used as the comparison baseline.

| Method | PSNR (dB, higher) | SSIM (higher) | LPIPS AlexNet v0.1 (lower) |
| --- | ---: | ---: | ---: |
| noisy | 31.671 | 0.8417 | 0.3095 |
| gaussian | 37.501 | 0.9614 | 0.1223 |
| oidn | 43.227 | 0.9896 | 0.0199 |
| v1_unet | 38.284 | 0.9502 | 0.0459 |
| v2_unet | 38.471 | 0.9523 | 0.0393 |

V2's mean PSNR change is **+0.187 dB**, with PSNR improving on
**85/120 scenes**. Mean LPIPS decreases by
**14.4%** relative to v1. The measured improvement is modest; v2
does not improve every image, and OIDN remains stronger. Gaussian blur still
has higher mean SSIM than either learned model, despite worse PSNR/LPIPS.

![V2 learning and paired comparison](v2-learning-and-paired-comparison.png)

## Files and reproducibility

protocol.json records the planned settings and limitations; dataset-sha256.json
identifies each accepted input. excluded-files.json records the corrupt file.
run/ contains config, training history, selected epoch, and splits. comparison/
contains all 600 per-scene/method metric rows, versions, checkpoint and data
hashes, summary statistics, and five worst-case comparison images. Paired
changes are in paired-changes.json. tests.log records 23 passing tests.

To retrain from the accepted dataset:

```powershell
python -m src.train --data data/production-v2/npz --manifest data/production-v2/splits.json --out checkpoints/production-v2-reproduction/unet --architecture unet --epochs 30 --patience 8 --width 16 --patch-size 64 --patches-per-scene 4 --batch-size 16 --lr 0.001 --dropout 0.1 --loss l1 --seed 42 --workers 0 --device cuda --cache-data
```

To compare the saved iterations:

```powershell
python -m src.evaluate --data data/production-v2/npz --manifest data/production-v2/splits.json --external-test --checkpoint v1_unet=checkpoints/production-v1/unet/best.pt --checkpoint v2_unet=checkpoints/production-v2/unet/best.pt --out reports/production-v2-reproduction --device cuda
```

## Interpretation and limits

This is evidence of a measured improvement iteration, not a guarantee of rubric
points or proof that more data alone caused it. Resolution, data volume, update
count, and potentially render sampling settings differ. Only one training seed
was run. Scene-ID checks cannot detect renamed or related underlying scenes.
The results apply to this procedural scene family and benchmark, not arbitrary
production renders. The fixed test results were not used to retune the model.
The partner owns the app work; no app files were changed in this experiment.

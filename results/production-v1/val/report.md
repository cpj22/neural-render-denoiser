# Evaluation report

Split: val; scenes: 50; device: cuda.

All quality metrics use the same fixed Reinhard + gamma float RGB transform.
PSNR/SSIM: higher is better. LPIPS: lower is better. Means weight scenes equally.

| Method | PSNR (dB) | SSIM | LPIPS | Inference ms |
| --- | ---: | ---: | ---: | ---: |
| noisy | 30.7913 | 0.8485 | 0.2683 | not measured |
| gaussian | 35.7042 | 0.9611 | 0.1173 | 0.5646 |
| oidn | 41.1109 | 0.9858 | 0.0248 | not measured |
| cnn | 36.1903 | 0.9396 | 0.0537 | 0.9914 |
| unet | 36.7164 | 0.9437 | 0.0360 | 2.9360 |
| attention_unet | 36.1941 | 0.9389 | 0.0580 | 3.4238 |

Model timing is one warmed, synchronized forward pass per scene, excluding I/O,
transfers and metrics. Gaussian timing is CPU filtering. OIDN was precomputed;
its render/denoise latency is not measured. These timings are not a benchmark.

LPIPS: v0.1, pretrained alex.

Worst cases ranked by attention_unet PSNR (lowest first). Crops maximize mean absolute display error;
they identify examples to inspect, not automatic explanations of failure causes.

## scene10433

![scene10433](previews/scene10433.png)

## scene10360

![scene10360](previews/scene10360.png)

## scene10478

![scene10478](previews/scene10478.png)

## scene10022

![scene10022](previews/scene10022.png)

## scene10150

![scene10150](previews/scene10150.png)


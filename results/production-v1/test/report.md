# Evaluation report

Split: test; scenes: 50; device: cuda.

All quality metrics use the same fixed Reinhard + gamma float RGB transform.
PSNR/SSIM: higher is better. LPIPS: lower is better. Means weight scenes equally.

| Method | PSNR (dB) | SSIM | LPIPS | Inference ms |
| --- | ---: | ---: | ---: | ---: |
| noisy | 31.2488 | 0.8611 | 0.2378 | not measured |
| gaussian | 35.9354 | 0.9638 | 0.1096 | 0.4907 |
| oidn | 40.7611 | 0.9861 | 0.0226 | not measured |
| cnn | 36.4345 | 0.9482 | 0.0447 | 0.7509 |
| unet | 36.8027 | 0.9513 | 0.0340 | 1.8452 |
| attention_unet | 36.4144 | 0.9473 | 0.0484 | 2.8697 |

Model timing is one warmed, synchronized forward pass per scene, excluding I/O,
transfers and metrics. Gaussian timing is CPU filtering. OIDN was precomputed;
its render/denoise latency is not measured. These timings are not a benchmark.

LPIPS: v0.1, pretrained alex.

Worst cases ranked by attention_unet PSNR (lowest first). Crops maximize mean absolute display error;
they identify examples to inspect, not automatic explanations of failure causes.

## scene10140

![scene10140](previews/scene10140.png)

## scene10357

![scene10357](previews/scene10357.png)

## scene10110

![scene10110](previews/scene10110.png)

## scene10142

![scene10142](previews/scene10142.png)

## scene10327

![scene10327](previews/scene10327.png)


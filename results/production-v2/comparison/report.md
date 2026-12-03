# Evaluation report

Split: test; scenes: 120; device: cuda.

All quality metrics use the same fixed Reinhard + gamma float RGB transform.
PSNR/SSIM: higher is better. LPIPS: lower is better. Means weight scenes equally.

| Method | PSNR (dB) | SSIM | LPIPS | Inference ms |
| --- | ---: | ---: | ---: | ---: |
| noisy | 31.6709 | 0.8417 | 0.3095 | not measured |
| gaussian | 37.5010 | 0.9614 | 0.1223 | 1.2549 |
| oidn | 43.2272 | 0.9896 | 0.0199 | not measured |
| v1_unet | 38.2838 | 0.9502 | 0.0459 | 1.4306 |
| v2_unet | 38.4705 | 0.9523 | 0.0393 | 1.3851 |

Model timing is one warmed, synchronized forward pass per scene, excluding I/O,
transfers and metrics. Gaussian timing is CPU filtering. OIDN was precomputed;
its render/denoise latency is not measured. These timings are not a benchmark.

LPIPS: v0.1, pretrained alex.

Worst cases ranked by v2_unet PSNR (lowest first). Crops maximize mean absolute display error;
they identify examples to inspect, not automatic explanations of failure causes.

## scene00429

![scene00429](previews/scene00429.png)

## scene00206

![scene00206](previews/scene00206.png)

## scene00457

![scene00457](previews/scene00457.png)

## scene00051

![scene00051](previews/scene00051.png)

## scene00778

![scene00778](previews/scene00778.png)


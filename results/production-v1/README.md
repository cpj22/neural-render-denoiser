# Initial denoising experiment: production-v1

500 independently randomized Blender Cycles scenes, 128x128, 4 noisy samples
and 512 reference samples. Split: 400 train / 50 validation / 50 test.

All three models used the same seed, inputs, optimizer, and maximum 30-epoch
budget. Checkpoints were selected on full-frame validation L1, not test metrics.
The validation-selected architecture was **unet**.

## Held-out test results

Mean of 50 per-scene scores. All metrics use fixed Reinhard + gamma float RGB.

| Method | PSNR (dB, up) | SSIM (up) | LPIPS AlexNet v0.1 (down) |
| --- | ---: | ---: | ---: |
| noisy | 31.249 | 0.8611 | 0.2378 |
| gaussian | 35.935 | 0.9638 | 0.1096 |
| oidn | 40.761 | 0.9861 | 0.0226 |
| cnn | 36.435 | 0.9482 | 0.0447 |
| unet | 36.803 | 0.9513 | 0.0340 |
| attention_unet | 36.414 | 0.9473 | 0.0484 |

![Test comparison](test-comparison.png)

## What these results show

U-Net was selected on validation loss and also has the best mean PSNR, SSIM,
and LPIPS among the three learned models on this test set. Its mean PSNR is
5.554 dB above noisy input and 0.867 dB above Gaussian blur. It improves PSNR
over noisy input on all 50 test scenes. OIDN still leads every mean quality
metric; this experiment does not match the production denoiser.

Gaussian blur has higher SSIM than the learned models, despite worse PSNR
and LPIPS. This matters: the learned models do not beat the simple filter on
every criterion. Attention did not improve on plain U-Net under this shared
30-epoch budget and seed. That is evidence about this experiment, not proof
that attention cannot help after different tuning or more data.

## Visual error analysis

The following are observations from the generated comparison images; they
are examples, not automatic diagnoses or new controlled experiments.

- [scene10140](test/previews/scene10140.png): the learned models suppress much
  of the noise but leave speckling around the reflective purple object's
  highlights. Gaussian blur loses sharper highlight structure. OIDN removes
  more noise while preserving the main visible bands.
- [scene10357](test/previews/scene10357.png): a difficult rounded green surface
  retains bright colored speckles in the learned outputs. OIDN produces a
  smoother surface, including smoothing detail still visible in the finite
  512-sample reference. More reference samples would help distinguish true
  fine detail from remaining reference noise.
- [scene10110](test/previews/scene10110.png): reflective curved surfaces and
  surrounding reflections remain grainy in the learned outputs; Gaussian
  blur softens the scene boundaries. These examples suggest reflections and
  rare bright samples as useful targets for future analysis.

The preview list was ranked by attention-U-Net PSNR, the last model passed
to the evaluator, rather than selected to make U-Net look best. Every panel
shows the same crop across methods.

## Learning curves

![Learning curves](learning-curves.png)

## Paired improvement versus noisy input

- cnn: mean PSNR change +5.186 dB; improved on 50/50 scenes.
- unet: mean PSNR change +5.554 dB; improved on 50/50 scenes.
- attention_unet: mean PSNR change +5.166 dB; improved on 50/50 scenes.

## Reproduction and files

See protocol.json for settings and source hashes, splits.json for scene membership,
dataset-sha256.json for the packed data fingerprints, environment.txt for installed
packages, runs/ for per-model histories and configs, and val/ and test/ for detailed
evaluation tables and worst-case images. Large raw data and checkpoints stay outside Git.

## Limits

These are actual trained-model results, but only an initial experiment: one seed,
a small synthetic scene family, and 128x128 images. Finite 512-sample references
still contain noise. This does not establish performance on photographs, arbitrary
production scenes, or other resolutions. No ablation, learning-rate search,
multiple-seed study, or out-of-distribution evaluation is claimed by these runs.
Timing in the reports is a single warmed forward pass per scene on a shared GPU,
not an end-to-end real-time benchmark. Test scores were not used to tune these runs.

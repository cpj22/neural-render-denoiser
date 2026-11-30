"""
Pack the per-pass EXRs from render_dataset.py into one .npz per scene, and
(optionally) save preview PNGs so you can eyeball the data.

Each .npz contains float16 arrays of shape (H, W, 3):
  noisy   - low-spp render (network input)
  albedo  - surface color, no lighting (aux input)
  normal  - surface normal in [-1, 1] (aux input)
  oidn    - Blender's OIDN denoise of the noisy render (baseline)
  clean   - high-spp render (target)
Radiance values are linear HDR (can exceed 1.0).

Usage (normal Python, not inside Blender):
  pip install OpenEXR numpy pillow
  python blender/extract_passes.py --raw data/raw --out data/npz --preview 8
"""

import argparse
import glob
import os
import re

import numpy as np
import OpenEXR

KEYS = ("noisy", "albedo", "normal", "oidn", "clean")


def read_exr_rgb(path):
    """Read the 3 color (RGB) or vector (XYZ) channels of an EXR as (H, W, 3)."""
    with OpenEXR.File(path, separate_channels=True) as f:
        ch = f.channels()
        names = ("R", "G", "B") if "R" in ch else ("X", "Y", "Z")
        return np.stack([ch[n].pixels for n in names], axis=-1).astype(np.float16)


def tonemap(x):
    """Simple Reinhard tonemap + gamma for previews only (not for training)."""
    x = np.clip(x.astype(np.float32), 0, None)
    x = x / (1.0 + x)
    return (np.clip(x ** (1 / 2.2), 0, 1) * 255).astype(np.uint8)


def save_preview(sample, path):
    from PIL import Image
    tiles = [tonemap(sample["noisy"]),
             (np.clip(sample["albedo"].astype(np.float32), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8),
             ((sample["normal"].astype(np.float32) * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8),
             tonemap(sample["oidn"]),
             tonemap(sample["clean"])]
    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)


def psnr(a, b):
    a = tonemap(a).astype(np.float32) / 255
    b = tonemap(b).astype(np.float32) / 255
    return 10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-10))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/npz")
    p.add_argument("--preview", type=int, default=0, help="save N preview PNGs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = sorted({re.match(r"(scene\d+)_", os.path.basename(f)).group(1)
                    for f in glob.glob(os.path.join(args.raw, "scene*_clean.exr"))})
    n_prev, stats = 0, []
    for name in names:
        paths = {k: os.path.join(args.raw, f"{name}_{k}.exr") for k in KEYS}
        if not all(os.path.exists(v) for v in paths.values()):
            print(f"skip {name}: incomplete")
            continue
        sample = {k: read_exr_rgb(v) for k, v in paths.items()}
        np.savez_compressed(os.path.join(args.out, f"{name}.npz"), **sample)
        stats.append((psnr(sample["noisy"], sample["clean"]), psnr(sample["oidn"], sample["clean"])))
        if n_prev < args.preview:
            save_preview(sample, os.path.join(args.out, f"{name}_preview.png"))
            n_prev += 1

    if stats:
        s = np.array(stats)
        print(f"packed {len(stats)} scenes -> {args.out}")
        print(f"sanity check (tonemapped PSNR vs clean): noisy {s[:, 0].mean():.2f} dB, "
              f"OIDN {s[:, 1].mean():.2f} dB  (OIDN should be clearly higher)")
        print("preview columns: noisy | albedo | normal | OIDN | clean")


if __name__ == "__main__":
    main()

"""Evaluate held-out scenes: python -m src.evaluate --help."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from src.baselines import gaussian_blur
from src.dataset import DenoisingDataset, SPLITS, read_splits
from src.metrics import LPIPSMetric, image_scores, tonemap
from src.model import load_model
from src.train import choose_device


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_specs(values):
    result = {}
    for value in values:
        label, separator, path = value.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError("Use --checkpoint label=path with a simple alphanumeric label.")
        if label in ("noisy", "gaussian", "oidn", "clean") or label in result:
            raise ValueError(f"Reserved or duplicate checkpoint label: {label}")
        result[label] = Path(path)
    return result


def verify_checkpoint_split(checkpoint, evaluation_splits, data, external_test=False):
    training_manifest = checkpoint.parent / "splits.json"
    if not training_manifest.is_file():
        raise ValueError(f"Missing training split provenance: {training_manifest}")
    if external_test:
        # A previous iteration may have entirely different dataset filenames.
        # Check its manifest without requiring those older pixels in this folder.
        saved = json.loads(training_manifest.read_text(encoding="utf-8"))
        if saved.get("version") != 1:
            raise ValueError("Unsupported checkpoint split manifest version.")
        seen, groups = set(), {}
        for split in SPLITS:
            names = saved.get(split)
            if not isinstance(names, list) or not names:
                raise ValueError("Checkpoint split manifest has an empty or invalid group.")
            for name in names:
                if not isinstance(name, str) or Path(name).name != name or not name.endswith(".npz") or name in seen:
                    raise ValueError("Invalid or duplicate filename in checkpoint splits.")
                seen.add(name)
            groups[split] = set(names)
        selected = {p.name for p in evaluation_splits["test"]}
        overlap = selected & (groups["train"] | groups["val"])
        if overlap:
            raise ValueError(f"External test overlaps checkpoint training/validation: {sorted(overlap)[:3]}")
        return
    training = read_splits(data, training_manifest)
    for split in SPLITS:
        if {p.name for p in training[split]} != {p.name for p in evaluation_splits[split]}:
            raise ValueError(f"Checkpoint and evaluation {split} membership differ: {checkpoint}")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def predict(model, item, device):
    channels = model.config["in_channels"]
    inputs = item["input"][:channels].unsqueeze(0).to(device)
    with torch.inference_mode():
        model(inputs)  # One untimed warmup per scene/shape.
        synchronize(device)
        started = time.perf_counter()
        log_rgb = model(inputs)
        synchronize(device)
        milliseconds = (time.perf_counter() - started) * 1000
        linear = torch.expm1(log_rgb.clamp_min(0))
    output = linear[0].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Model prediction overflowed or contains non-finite values.")
    return output, milliseconds


def summarize(rows):
    summary = []
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        entry = {"method": method, "scenes": len(selected)}
        for metric in ("psnr", "ssim", "lpips", "inference_ms"):
            values = [row[metric] for row in selected if row[metric] is not None]
            entry[metric + "_mean"] = float(np.mean(values)) if values else None
            entry[metric + "_std"] = float(np.std(values)) if values else None
        summary.append(entry)
    return summary


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_comparison(frames, path, primary):
    """Labeled full frames, worst 32px error crop, and absolute display error."""
    names = list(frames)
    h, w = frames["clean"].shape[:2]
    error = np.abs(frames[primary] - frames["clean"]).mean(axis=2)
    size = min(32, h, w)
    pooled = F.avg_pool2d(torch.from_numpy(error)[None, None], size, stride=1)[0, 0]
    top, left = np.unravel_index(int(pooled.argmax()), pooled.shape)
    tile_w, tile_h = max(w, 140), h + 24
    canvas = Image.new("RGB", (tile_w * (len(names) + 1), tile_h * 2), "white")
    draw = ImageDraw.Draw(canvas)
    def image(array):
        return Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8))
    for index, name in enumerate(names):
        x = index * tile_w
        canvas.paste(image(frames[name]), (x, 24))
        draw.text((x + 3, 4), name, fill="black")
        crop = frames[name][top:top + size, left:left + size]
        canvas.paste(image(crop).resize((w, h), Image.Resampling.NEAREST), (x, tile_h + 24))
        draw.text((x + 3, tile_h + 4), f"crop ({left},{top})", fill="black")
    x = len(names) * tile_w
    heat = np.repeat(np.clip(error[..., None] * 4, 0, 1), 3, axis=2)
    canvas.paste(image(heat), (x, 24))
    draw.text((x + 3, 4), "abs error x4", fill="black")
    draw.text((x + 3, tile_h + 4), primary, fill="black")
    canvas.save(path)
    return {"left": int(left), "top": int(top), "size": size}


def evaluate(args):
    if args.previews < 0 or not np.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError("previews must be nonnegative and sigma finite/positive.")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    device = choose_device(args.device)
    splits = read_splits(args.data, args.manifest)
    if args.external_test and args.split != "test":
        raise ValueError("--external-test is restricted to a held-out test split.")
    files = splits[args.split]
    specs = checkpoint_specs(args.checkpoint)
    models, model_info = {}, {}
    for name, path in specs.items():
        verify_checkpoint_split(path, splits, args.data, args.external_test)
        models[name] = load_model(path, device)
        model_info[name] = {"checkpoint": str(path), "sha256": sha256(path),
                            "model_config": models[name].config}
    dataset = DenoisingDataset(files)
    # Preflight all selected scenes before downloading metric weights or writing output.
    minimum = 7 if args.skip_lpips else 64
    for index in range(len(dataset)):
        if min(dataset[index]["clean"].shape[-2:]) < minimum:
            raise ValueError(f"Selected scenes must be at least {minimum}x{minimum}.")
    perceptual = None if args.skip_lpips else LPIPSMetric(device, args.lpips_net, args.cache_dir)
    rows, worst = [], []
    primary = list(models)[-1] if models else "oidn"
    for index, path in enumerate(files):
        item = dataset[index]
        linear = {key: item[key].permute(1, 2, 0).numpy() for key in ("noisy", "oidn", "clean")}
        started = time.perf_counter()
        linear["gaussian"] = gaussian_blur(linear["noisy"], args.sigma)
        times = {"noisy": None, "oidn": None, "gaussian": (time.perf_counter() - started) * 1000}
        for name, model in models.items():
            linear[name], times[name] = predict(model, item, device)
        order = ["noisy", "gaussian", "oidn", *models]
        frames = {name: tonemap(linear[name]) for name in [*order, "clean"]}
        for name in order:
            scores = image_scores(frames[name], frames["clean"], perceptual)
            rows.append(dict(scene=path.stem, method=name, **scores, inference_ms=times[name]))
        primary_row = next(row for row in reversed(rows) if row["method"] == primary)
        if args.previews:
            worst.append((primary_row["psnr"], path.stem, frames))
            worst.sort(key=lambda candidate: (candidate[0], candidate[1]))
            del worst[args.previews:]
        print(f"Evaluated {index + 1}/{len(files)}: {path.stem}", flush=True)
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "per_scene.csv", rows)
    write_csv(out / "summary.csv", summary)
    versions = {name: importlib.metadata.version(name)
                for name in ("torch", "numpy", "scipy", "scikit-image", "pillow")}
    if not args.skip_lpips:
        versions["lpips"] = importlib.metadata.version("lpips")
        versions["torchvision"] = importlib.metadata.version("torchvision")
    metadata = dict(options=vars(args), device=str(device), versions=versions,
                    checkpoints=model_info, manifest_sha256=sha256(args.manifest),
                    samples={p.name: sha256(p) for p in files}, summary=summary,
                    transform="Reinhard max(x,0)/(1+max(x,0)), gamma 1/2.2; float RGB",
                    psnr_cap_db=120, lpips_enabled=not args.skip_lpips)
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "splits.json").write_text(Path(args.manifest).read_text(encoding="utf-8"), encoding="utf-8")
    worst_cases = []
    if worst:
        (out / "previews").mkdir()
        for score, scene, frames in worst:
            filename = f"previews/{scene}.png"
            crop = save_comparison(frames, out / filename, primary)
            worst_cases.append(dict(scene=scene, method=primary, psnr=score, image=filename, crop=crop))
    (out / "worst_cases.json").write_text(json.dumps(worst_cases, indent=2) + "\n", encoding="utf-8")
    def fmt(value):
        return "not measured" if value is None else f"{value:.4f}"
    report = ["# Evaluation report", "", f"Split: {args.split}; scenes: {len(files)}; device: {device}.", "",
              "All quality metrics use the same fixed Reinhard + gamma float RGB transform.",
              "PSNR/SSIM: higher is better. LPIPS: lower is better. Means weight scenes equally.", "",
              "| Method | PSNR (dB) | SSIM | LPIPS | Inference ms |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        report.append("| " + " | ".join([row["method"], *[fmt(row[key + "_mean"])
                      for key in ("psnr", "ssim", "lpips", "inference_ms")]]) + " |")
    report += ["", "Model timing is one warmed, synchronized forward pass per scene, excluding I/O,",
               "transfers and metrics. Gaussian timing is CPU filtering. OIDN was precomputed;",
               "its render/denoise latency is not measured. These timings are not a benchmark.", "",
               "LPIPS: " + ("disabled explicitly; not measured." if args.skip_lpips else f"v0.1, pretrained {args.lpips_net}."), "",
               f"Worst cases ranked by {primary} PSNR (lowest first). Crops maximize mean absolute display error;",
               "they identify examples to inspect, not automatic explanations of failure causes.", ""]
    for case in worst_cases:
        report += [f"## {case['scene']}", "", f"![{case['scene']}]({case['image']})", ""]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved evaluation to {out}", flush=True)
    return metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/npz")
    parser.add_argument("--manifest", default="data/splits.json")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--out", required=True, help="New directory for reports")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--previews", type=int, default=5)
    parser.add_argument("--lpips-net", choices=("alex", "squeeze"), default="alex")
    parser.add_argument("--cache-dir", default="data/metric-cache")
    parser.add_argument("--skip-lpips", action="store_true", help="Report LPIPS as unmeasured; never invent a score")
    parser.add_argument("--external-test", action="store_true", help="Compare iterations on a common test set; reject training/validation scene overlap")
    return parser.parse_args(argv)


def main():
    try:
        evaluate(parse_args())
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error


if __name__ == "__main__":
    main()

"""Train a denoiser: python -m src.train --help."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.dataset import DenoisingDataset, make_loader, read_splits
from src.model import ARCHITECTURES, Denoiser


def choose_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else
                            "mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable on this computer.")
    return torch.device(requested)


def display_rgb(log_rgb):
    """Reinhard-tonemapped linear RGB, without gamma, stably from log1p RGB."""
    return -torch.expm1(-log_rgb.clamp_min(0))


def ssim_score(a, b):
    """Differentiable local SSIM on [0,1] RGB using a 7x7 box window.

    Valid windows avoid padded-border bias; tiny images use the largest
    fitting odd window. This training loss is not a replacement for the
    separately specified final evaluation metrics.
    """
    window = min(7, a.shape[-2], a.shape[-1])
    window -= 1 - window % 2
    mean = lambda x: F.avg_pool2d(x, window, stride=1)
    ma, mb = mean(a), mean(b)
    va = (mean(a * a) - ma.square()).clamp_min(0)
    vb = (mean(b * b) - mb.square()).clamp_min(0)
    covariance = mean(a * b) - ma * mb
    score = ((2 * ma * mb + 0.01**2) * (2 * covariance + 0.03**2)
             / ((ma.square() + mb.square() + 0.01**2) * (va + vb + 0.03**2)))
    return score.mean()


def denoising_loss(prediction, target, loss="l1", ssim_weight=0.2):
    value = F.l1_loss(prediction, target)
    if loss == "l1_ssim":
        value = value + ssim_weight * (1 - ssim_score(display_rgb(prediction), display_rgb(target)))
    elif loss != "l1":
        raise ValueError(f"Unknown loss {loss!r}")
    return value


def run_epoch(model, loader, device, loss, ssim_weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            inputs, target = batch["input"].to(device), batch["target"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            value = denoising_loss(prediction, target, loss, ssim_weight)
            if not torch.isfinite(value):
                raise ValueError("Non-finite loss; check data and learning rate.")
            if training:
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total += value.item() * inputs.shape[0]
            count += inputs.shape[0]
    if count == 0:
        raise ValueError("Cannot train or validate an empty loader.")
    return total / count


def atomic_checkpoint(state, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def validate_args(args):
    for name in ("epochs", "batch_size", "patch_size", "patches_per_scene", "width", "patience"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive.")
    if args.patch_size < 4:
        raise ValueError("patch_size must be at least 4.")
    if args.workers < 0 or not 0 <= args.dropout < 1:
        raise ValueError("workers must be nonnegative and dropout must be in [0,1).")
    for name in ("lr", "weight_decay", "ssim_weight", "min_delta"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name == "lr" and value == 0):
            raise ValueError(f"Invalid {name}.")


def train(args):
    validate_args(args)
    if args.cache_data and args.workers != 0:
        raise ValueError("Use --workers 0 with --cache-data to avoid duplicating the RAM cache.")
    device = choose_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    splits = read_splits(args.data, args.manifest)
    train_data = DenoisingDataset(
        splits["train"], training=True, patch_size=args.patch_size,
        augment=not args.no_augment, use_aux=not args.rgb_only,
        patches_per_scene=args.patches_per_scene,
        cache_data=args.cache_data,
    )
    val_data = DenoisingDataset(splits["val"], use_aux=not args.rgb_only, cache_data=args.cache_data)
    # Validate dimensions and all selected data before creating run artifacts.
    for dataset in (train_data, val_data):
        for index in range(len(dataset.files)):
            dataset[index * dataset.patches_per_scene]
    model = Denoiser(args.architecture, 3 if args.rgb_only else 9, args.width, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, args.patience // 3),
    )
    # Training loader last: make_loader seeds main-process crop sampling.
    val_loader = make_loader(val_data, batch_size=1, num_workers=args.workers, seed=args.seed)
    train_loader = make_loader(train_data, batch_size=args.batch_size,
                               num_workers=args.workers, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(device_used=str(device), torch_version=str(torch.__version__),
                  parameters=sum(p.numel() for p in model.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    (out / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Device: {device}; model: {args.architecture}; parameters: {config['parameters']}", flush=True)
    best_loss, stopping_best, best_epoch, stale = float("inf"), float("inf"), 0, 0
    fields = ("epoch", "train_loss", "val_loss", "lr", "seconds")
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss = run_epoch(model, train_loader, device, args.loss, args.ssim_weight, optimizer)
            val_loss = run_epoch(model, val_loader, device, args.loss, args.ssim_weight)
            scheduler.step(val_loss)
            # Always save the actual lowest validation loss as best.pt.
            improved = val_loss < best_loss
            significant = val_loss < stopping_best - args.min_delta
            if improved:
                best_loss, best_epoch = val_loss, epoch
            if significant:
                stopping_best = val_loss
            stale = 0 if significant else stale + 1
            row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                       lr=learning_rate, seconds=time.perf_counter() - started)
            writer.writerow(row)
            handle.flush()
            state = dict(format_version=1, epoch=epoch, model_config=model.config,
                         model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                         scheduler_state=scheduler.state_dict(), best_val_loss=best_loss,
                         best_epoch=best_epoch, config=config)
            atomic_checkpoint(state, out / "last.pt")
            if improved:
                atomic_checkpoint(state, out / "best.pt")
            print(f"Epoch {epoch}: train={train_loss:.6f} val={val_loss:.6f} lr={learning_rate:g}", flush=True)
            if stale >= args.patience:
                print("Early stopping: validation improvement below min_delta.", flush=True)
                break
    summary = dict(best_epoch=best_epoch, best_val_loss=best_loss, epochs_completed=epoch,
                   stopped_early=epoch < args.epochs, device=str(device))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/npz")
    parser.add_argument("--manifest", default="data/splits.json")
    parser.add_argument("--out", required=True, help="New output directory; never overwritten")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="unet")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-scene", type=int, default=8)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=("l1", "l1_ssim"), default="l1")
    parser.add_argument("--ssim-weight", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--cache-data", action="store_true", help="Cache float32 samples in RAM; requires workers=0")
    return parser.parse_args(argv)


def main():
    try:
        train(parse_args())
    except (ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()

"""Scene splits and PyTorch loading for the five-array Blender NPZ format.

Run ``python -m src.dataset --help`` from the repository root.
"""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

KEYS = ("noisy", "albedo", "normal", "oidn", "clean")
SPLITS = ("train", "val", "test")


def scene_files(root):
    files = sorted(Path(root).glob("scene*.npz"))
    if not files:
        raise ValueError(f"No scene*.npz samples found in {root}. Render and pack data first.")
    return files


def create_splits(root, output, seed=42):
    """Freeze an approximately 80/10/10 split, with at least one scene per set.

    Each current renderer index produces an independent scene. If future data
    has multiple views of one scene, group those views before splitting.
    Existing manifests are never overwritten.
    """
    files = scene_files(root)
    if len(files) < 3:
        raise ValueError("At least 3 scenes are required for separate train/val/test sets.")
    names = [p.name for p in files]
    random.Random(seed).shuffle(names)
    n_val = n_test = max(1, int(len(names) * 0.1))
    n_train = len(names) - n_val - n_test
    manifest = {
        "version": 1, "seed": seed,
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def read_splits(root, manifest):
    with Path(manifest).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("version") != 1:
        raise ValueError("Unsupported split manifest version.")
    seen = set()
    result = {}
    for split in SPLITS:
        names = data.get(split)
        if not isinstance(names, list) or not names:
            raise ValueError(f"Split {split} must contain at least one filename.")
        result[split] = []
        for name in names:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".npz"):
                raise ValueError(f"Invalid scene filename: {name!r}")
            if name in seen:
                raise ValueError(f"Scene appears more than once in manifest: {name}")
            seen.add(name)
            path = Path(root) / name
            if not path.is_file():
                raise ValueError(f"Scene in manifest does not exist: {path}")
            result[split].append(path)
    return result


def load_sample(path):
    """Validate every pass and expand half precision before HDR arithmetic."""
    with np.load(path, allow_pickle=False) as archive:
        missing = set(KEYS) - set(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        arrays = {}
        shape = None
        for key in KEYS:
            value = archive[key]
            if value.ndim != 3 or value.shape[2] != 3 or min(value.shape[:2]) == 0:
                raise ValueError(f"{path}: {key} must have shape (H, W, 3), got {value.shape}")
            if not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"{path}: {key} must contain floating-point pixels")
            value = value.astype(np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} contains NaN or infinity")
            if shape is not None and value.shape != shape:
                raise ValueError(f"{path}: image passes have different shapes")
            shape = value.shape
            arrays[key] = value
    return arrays


class DenoisingDataset(Dataset):
    """Return CHW float32 tensors, with optional aligned crops and flips.

    ``input`` is log1p(max(noisy, 0)), optionally followed by albedo and
    normals (9 channels total). ``target`` is log1p(max(clean, 0)). Other
    pass tensors retain their original linear values for later evaluation.
    Flip augmentation reindexes pixels in every pass identically; normal
    vectors retain their original coordinate frame and component values.
    """

    def __init__(self, files, training=False, patch_size=None, augment=False,
                 use_aux=True, patches_per_scene=1, cache_data=False):
        self.files = [Path(p) for p in files]
        if not self.files:
            raise ValueError("Dataset must contain at least one scene.")
        if patch_size is not None and patch_size < 1:
            raise ValueError("patch_size must be positive or None.")
        if patches_per_scene < 1:
            raise ValueError("patches_per_scene must be positive.")
        if not training and (augment or patches_per_scene != 1):
            raise ValueError("Evaluation forbids augmentation and repeated scenes.")
        self.training = training
        self.patch_size = patch_size
        self.augment = augment
        self.use_aux = use_aux
        self.patches_per_scene = patches_per_scene
        self.cache_data = cache_data
        self._cache = {}

    def __len__(self):
        return len(self.files) * self.patches_per_scene

    def __getitem__(self, index):
        path = self.files[index // self.patches_per_scene]
        if self.cache_data:
            if path not in self._cache:
                self._cache[path] = load_sample(path)
            arrays = self._cache[path]
        else:
            arrays = load_sample(path)
        h, w, _ = arrays["noisy"].shape
        if self.patch_size is not None:
            size = self.patch_size
            if size > min(h, w):
                raise ValueError(f"{path}: patch size {size} exceeds image size {h}x{w}")
            if self.training:
                top = torch.randint(h - size + 1, ()).item()
                left = torch.randint(w - size + 1, ()).item()
            else:
                top, left = (h - size) // 2, (w - size) // 2
            arrays = {k: v[top:top + size, left:left + size] for k, v in arrays.items()}
        if self.augment:
            for axis in (0, 1):
                if torch.rand(()).item() < 0.5:
                    arrays = {k: np.flip(v, axis=axis) for k, v in arrays.items()}
        tensors = {k: torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1)))
                   for k, v in arrays.items()}
        features = [torch.log1p(tensors["noisy"].clamp_min(0))]
        if self.use_aux:
            features += [tensors["albedo"], tensors["normal"]]
        return {
            "scene": path.stem,
            "input": torch.cat(features, dim=0),
            "target": torch.log1p(tensors["clean"].clamp_min(0)),
            **tensors,
        }


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(dataset, batch_size=8, num_workers=0, seed=42):
    """Use a fresh loader and the same seed to reproduce a sampling sequence.

    num_workers=0 is the portable default. Full-frame batches require equal
    image dimensions. Keep Windows multiprocessing calls inside a main guard.
    """
    if num_workers == 0:
        # Crops run in this process, rather than in seeded worker processes.
        torch.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=dataset.training,
        num_workers=num_workers, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed), drop_last=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Freeze scene-level train/val/test membership")
    split.add_argument("--data", default="data/npz")
    split.add_argument("--output", default="data/splits.json")
    split.add_argument("--seed", type=int, default=42)
    inspect = commands.add_parser("inspect", help="Validate samples and load a first batch")
    inspect.add_argument("--data", default="data/npz")
    inspect.add_argument("--manifest", help="Use a saved split; otherwise inspect all scenes")
    inspect.add_argument("--split", choices=SPLITS, default="train")
    inspect.add_argument("--patch-size", type=int)
    inspect.add_argument("--rgb-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "split":
            result = create_splits(args.data, args.output, args.seed)
            print({key: len(result[key]) for key in SPLITS})
            print(f"Saved {args.output}")
        else:
            files = (read_splits(args.data, args.manifest)[args.split]
                     if args.manifest else scene_files(args.data))
            dataset = DenoisingDataset(files, patch_size=args.patch_size, use_aux=not args.rgb_only)
            for i in range(len(dataset)):
                dataset[i]
            batch = next(iter(make_loader(dataset, batch_size=1)))
            print(f"Validated {len(dataset)} scenes")
            print({key: tuple(value.shape) for key, value in batch.items() if key != "scene"})
            print("All scenes inspected without a split" if not args.manifest else f"Split: {args.split}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

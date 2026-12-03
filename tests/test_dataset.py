"""Contract checks for leakage, alignment, HDR handling, and corrupt data."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.dataset import (KEYS, DenoisingDataset, create_splits, load_sample,
                         make_loader, read_splits)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Every pixel has a unique value so misaligned crops/flips are visible.
        self.image = np.arange(8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3) / 20
        self.files = []
        for i in range(10):
            path = self.root / f"scene{i:05d}.npz"
            np.savez_compressed(path, **{k: self.image for k in KEYS})
            self.files.append(path)

    def test_splits_are_disjoint_repeatable_and_frozen(self):
        first = create_splits(self.root, self.root / "split.json")
        second = create_splits(self.root, self.root / "second.json")
        self.assertEqual(first, second)
        sets = [set(first[k]) for k in ("train", "val", "test")]
        self.assertEqual([len(s) for s in sets], [8, 1, 1])
        self.assertEqual(len(set.union(*sets)), 10)
        np.savez(self.root / "scene99999.npz", **{k: self.image for k in KEYS})
        frozen = read_splits(self.root, self.root / "split.json")
        self.assertEqual(sum(map(len, frozen.values())), 10)
        with self.assertRaises(FileExistsError):
            create_splits(self.root, self.root / "split.json")

    def test_manifest_rejects_leakage_and_missing_files(self):
        path = self.root / "split.json"
        manifest = create_splits(self.root, path)
        manifest["test"] = manifest["train"][:1]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "more than once"):
            read_splits(self.root, path)
        manifest["test"] = ["missing.npz"]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "does not exist"):
            read_splits(self.root, path)

    def test_crop_and_flip_preserve_pass_alignment(self):
        dataset = DenoisingDataset(self.files, training=True, patch_size=4,
                                   augment=True, patches_per_scene=3)
        self.assertEqual(len(dataset), 30)
        for seed in range(8):
            torch.manual_seed(seed)
            item = dataset[0]
            self.assertEqual(item["input"].shape, (9, 4, 4))
            for key in KEYS:
                torch.testing.assert_close(item[key], item["clean"])
            torch.testing.assert_close(item["input"][:3], item["target"])
            torch.testing.assert_close(item["input"][6:], item["normal"])

    def test_reference_and_baseline_never_enter_inputs(self):
        arrays = {k: self.image.copy() for k in KEYS}
        arrays["clean"][:] = 100
        arrays["oidn"][:] = 200
        arrays["normal"][:] = -0.5
        arrays["noisy"][0, 0] = -1
        np.savez(self.files[0], **arrays)
        item = DenoisingDataset([self.files[0]])[0]
        expected = torch.from_numpy(np.maximum(arrays["noisy"], 0).transpose(2, 0, 1)).log1p()
        torch.testing.assert_close(item["input"][:3], expected)
        self.assertTrue(torch.all(item["input"][6:] == -0.5))
        torch.testing.assert_close(torch.expm1(item["target"]), item["clean"])
        self.assertGreater(item["noisy"].max().item(), 1)
        self.assertEqual(DenoisingDataset([self.files[0]], use_aux=False)[0]["input"].shape[0], 3)

    def test_evaluation_is_deterministic_and_training_can_repeat(self):
        dataset = DenoisingDataset(self.files, patch_size=4)
        torch.testing.assert_close(dataset[0]["input"], dataset[0]["input"])
        with self.assertRaises(ValueError):
            DenoisingDataset(self.files, augment=True)
        with self.assertRaises(ValueError):
            DenoisingDataset(self.files, patches_per_scene=2)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            DenoisingDataset(self.files, patch_size=16)[0]

    def test_seeded_loader_reproduces_order_and_crops(self):
        dataset = DenoisingDataset(self.files, training=True, patch_size=4, augment=True)
        def sample():
            return [(b["scene"], b["input"].clone())
                    for b in make_loader(dataset, batch_size=3, seed=17)]
        first, second = sample(), sample()
        self.assertEqual(sum(len(names) for names, _ in first), 10)
        for (names_a, a), (names_b, b) in zip(first, second):
            self.assertEqual(names_a, names_b)
            torch.testing.assert_close(a, b)

    def test_invalid_samples_fail_with_a_reason(self):
        arrays = {k: self.image.copy() for k in KEYS}
        arrays.pop("normal")
        np.savez(self.files[0], **arrays)
        with self.assertRaisesRegex(ValueError, "missing arrays"):
            load_sample(self.files[0])
        arrays["normal"] = np.full_like(self.image, np.nan)
        np.savez(self.files[0], **arrays)
        with self.assertRaisesRegex(ValueError, "NaN"):
            load_sample(self.files[0])
        arrays["normal"] = self.image[:4]
        np.savez(self.files[0], **arrays)
        with self.assertRaisesRegex(ValueError, "different shapes"):
            load_sample(self.files[0])
        with self.assertRaisesRegex(ValueError, "At least 3"):
            small = self.root / "small"
            small.mkdir()
            np.savez(small / "scene00000.npz", **{k: self.image for k in KEYS})
            create_splits(small, small / "split.json")

    def test_windows_worker_loading(self):
        dataset = DenoisingDataset(self.files[:3], training=True, patch_size=4, augment=True)
        batches = list(make_loader(dataset, batch_size=2, num_workers=2, seed=17))
        self.assertEqual(sum(len(b["scene"]) for b in batches), 3)
        for batch in batches:
            torch.testing.assert_close(batch["noisy"], batch["clean"])
            self.assertTrue(torch.isfinite(batch["input"]).all())

    def test_ram_cache_does_not_freeze_crops_or_modify_samples(self):
        dataset = DenoisingDataset(self.files, training=True, patch_size=4, cache_data=True)
        torch.manual_seed(3)
        first = dataset[0]
        first["noisy"].fill_(999)
        torch.manual_seed(3)
        again = dataset[0]
        self.assertFalse((again["noisy"] == 999).any())
        self.assertEqual(len(dataset._cache), 1)
        torch.manual_seed(9)
        different = dataset[0]
        self.assertFalse(torch.equal(again["input"], different["input"]))


if __name__ == "__main__":
    unittest.main()

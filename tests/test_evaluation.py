"""Metric and report contracts. Synthetic scores are not project results."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from src.baselines import gaussian_blur
from src.dataset import KEYS, create_splits
from src.evaluate import checkpoint_specs, evaluate, parse_args, summarize, verify_checkpoint_split
from src.metrics import LPIPSMetric, image_scores, tonemap
from src.model import Denoiser


class MetricTests(unittest.TestCase):
    def test_metric_identity_and_known_psnr(self):
        a = np.full((16, 19, 3), 0.4, dtype=np.float32)
        scores = image_scores(a, a)
        self.assertEqual(scores["psnr"], 120)
        self.assertAlmostEqual(scores["ssim"], 1)
        self.assertIsNone(scores["lpips"])
        shifted = image_scores(a + 0.1, a)
        self.assertAlmostEqual(shifted["psnr"], 20, places=5)
        self.assertLess(shifted["ssim"], 1)

    def test_tonemap_preserves_hdr_and_rejects_bad_pixels(self):
        values = np.array([-1, 0, 1, 100], dtype=np.float32)
        mapped = tonemap(values)
        self.assertEqual(mapped[0], 0)
        self.assertTrue(0 < mapped[2] < mapped[3] < 1)
        with self.assertRaises(ValueError):
            tonemap(np.array([np.inf]))
        with self.assertRaises(ValueError):
            image_scores(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)))
        with self.assertRaises(ValueError):
            image_scores(np.zeros((8, 8, 3)), np.ones((8, 8, 3)) * 2)

    def test_gaussian_filters_space_without_channel_mixing(self):
        image = np.zeros((16, 16, 3), dtype=np.float32)
        image[8, 8, 0] = 10
        blurred = gaussian_blur(image)
        self.assertGreater(blurred[8, 8, 0], 0)
        self.assertLess(blurred[8, 8, 0], 10)
        self.assertGreater(blurred[8, 9, 0], 0)
        np.testing.assert_array_equal(blurred[..., 1:], 0)
        np.testing.assert_allclose(gaussian_blur(np.ones_like(image)), 1)
        with self.assertRaises(ValueError):
            gaussian_blur(image, sigma=0)

    def test_lpips_adapter_scales_rgb_and_disables_gradients(self):
        observed = []
        class Capture(torch.nn.Module):
            def forward(self, a, b):
                observed.append((a, b, torch.is_grad_enabled()))
                return (a - b).square().mean()
        adapter = LPIPSMetric.__new__(LPIPSMetric)
        adapter.device, adapter.model = torch.device("cpu"), Capture()
        score = adapter(np.zeros((64, 64, 3), dtype=np.float32),
                        np.ones((64, 64, 3), dtype=np.float32))
        self.assertEqual(score, 4)
        a, b, gradients = observed[0]
        self.assertEqual(a.shape, (1, 3, 64, 64))
        self.assertTrue((a == -1).all() and (b == 1).all())
        self.assertFalse(gradients)

    def test_summary_weights_scenes_equally(self):
        rows = [dict(method="noisy", psnr=value, ssim=0.5, lpips=None, inference_ms=None)
                for value in (10, 30)]
        result = summarize(rows)[0]
        self.assertEqual(result["psnr_mean"], 20)
        self.assertEqual(result["psnr_std"], 10)
        self.assertIsNone(result["lpips_mean"])
        with self.assertRaises(ValueError):
            checkpoint_specs(["noisy=weights.pt"])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        rng = np.random.default_rng(12)
        for i in range(5):
            clean = rng.uniform(0.2, 1, size=(16, 19, 3)).astype(np.float32)
            arrays = {key: clean.copy() for key in KEYS}
            arrays["noisy"] += rng.normal(0, 0.1, size=clean.shape).astype(np.float32)
            np.savez(self.data / f"scene{i:05d}.npz", **arrays)
        self.manifest = self.root / "splits.json"
        self.splits = create_splits(self.data, self.manifest)

    def args(self, name="report"):
        return parse_args(["--data", str(self.data), "--manifest", str(self.manifest),
                           "--out", str(self.root / name), "--skip-lpips", "--device", "cpu"])

    def test_baseline_report_uses_only_selected_scenes(self):
        # An evaluation run must not read training pixels.
        (self.data / self.splits["train"][0]).write_bytes(b"invalid training pixels")
        result = evaluate(self.args())
        out = self.root / "report"
        self.assertEqual({r["method"] for r in result["summary"]}, {"noisy", "gaussian", "oidn"})
        self.assertFalse(result["lpips_enabled"])
        with (out / "per_scene.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["scene"] + ".npz" for r in rows}, set(self.splits["test"]))
        self.assertTrue(all(r["lpips"] == "" for r in rows))
        worst = json.loads((out / "worst_cases.json").read_text())
        with Image.open(out / worst[0]["image"]) as preview:
            self.assertGreater(preview.width, 19)
        self.assertEqual(json.loads((out / "summary.json").read_text())["summary"], result["summary"])
        self.assertIn("not measured", (out / "report.md").read_text())
        with self.assertRaises(FileExistsError):
            evaluate(self.args())

    def test_rgb_and_aux_checkpoints_match_noisy_at_initialization(self):
        specs = []
        for channels in (3, 9):
            folder = self.root / f"model{channels}"
            folder.mkdir()
            (folder / "splits.json").write_text(self.manifest.read_text())
            model = Denoiser("cnn", in_channels=channels, width=4)
            path = folder / "best.pt"
            torch.save(dict(format_version=1, model_config=model.config, model_state=model.state_dict()), path)
            specs.append(f"rgb{channels}={path}")
        args = self.args()
        args.checkpoint = specs
        results = evaluate(args)
        methods = {row["method"]: row for row in results["summary"]}
        for label in ("rgb3", "rgb9"):
            self.assertAlmostEqual(methods[label]["psnr_mean"], methods["noisy"]["psnr_mean"], places=4)
            self.assertGreater(methods[label]["inference_ms_mean"], 0)
        changed = json.loads(self.manifest.read_text())
        changed["train"][0], changed["test"][0] = changed["test"][0], changed["train"][0]
        self.manifest.write_text(json.dumps(changed))
        args.out = str(self.root / "mismatched")
        with self.assertRaisesRegex(ValueError, "membership differ"):
            evaluate(args)
        self.assertFalse(Path(args.out).exists())

    def test_invalid_sizes_do_not_silently_resize_for_lpips(self):
        args = self.args()
        args.skip_lpips = False
        with self.assertRaisesRegex(ValueError, "64x64"):
            evaluate(args)
        self.assertFalse(Path(args.out).exists())

    def test_external_test_rejects_training_and_validation_overlap(self):
        from src.dataset import read_splits
        checkpoint = self.root / "best.pt"
        splits = read_splits(self.data, self.manifest)
        verify_checkpoint_split(checkpoint, splits, self.data, external_test=True)
        for group in ("train", "val"):
            mixed = dict(splits)
            mixed["test"] = splits[group]
            with self.assertRaisesRegex(ValueError, "overlaps"):
                verify_checkpoint_split(checkpoint, mixed, self.data, external_test=True)
        args = self.args()
        args.external_test, args.split = True, "val"
        with self.assertRaisesRegex(ValueError, "restricted"):
            evaluate(args)


if __name__ == "__main__":
    unittest.main()

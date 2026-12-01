"""Training mechanics; synthetic fixtures are not project evaluation data."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.dataset import KEYS, create_splits
from src.model import ARCHITECTURES, Denoiser, load_model
from src.train import (choose_device, denoising_loss, display_rgb, parse_args,
                       ssim_score, train)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_all_models_preserve_odd_dimensions_and_backpropagate(self):
        for name in ARCHITECTURES:
            for channels in (3, 9):
                with self.subTest(name=name, channels=channels):
                    model = Denoiser(name, channels, width=4)
                    x = torch.rand(2, channels, 13, 17)
                    prediction = model(x)
                    self.assertEqual(prediction.shape, (2, 3, 13, 17))
                    torch.testing.assert_close(prediction, x[:, :3])
                    loss = denoising_loss(prediction, torch.zeros_like(prediction), "l1_ssim")
                    loss.backward()
                    self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
                    self.assertTrue(all(torch.isfinite(p.grad).all()
                                        for p in model.parameters() if p.grad is not None))

    def test_attention_and_encoder_learn_after_first_update(self):
        model = Denoiser("attention_unet", width=4, dropout=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        x = torch.rand(1, 9, 12, 12)
        for _ in range(2):
            optimizer.zero_grad()
            model(x).square().mean().backward()
            optimizer.step()
        self.assertGreater(model.encoder1[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.attention.attention.in_proj_weight.grad.abs().sum().item(), 0)

    def test_ssim_and_tonemap_contract(self):
        a = torch.rand(2, 3, 11, 13)
        torch.testing.assert_close(ssim_score(a, a), torch.tensor(1.0))
        self.assertLess(ssim_score(a, 1-a).item(), 1)
        torch.testing.assert_close(display_rgb(torch.log1p(a)), a / (1+a))
        for mode in ("l1", "l1_ssim"):
            self.assertAlmostEqual(denoising_loss(a, a, mode).item(), 0, places=6)

    def test_bad_configuration_and_input(self):
        for config in ({"architecture": "bad"}, {"width": 0}, {"dropout": 1}):
            with self.assertRaises(ValueError):
                Denoiser(**config)
        with self.assertRaises(ValueError):
            Denoiser()(torch.rand(1, 3, 8, 8))
        with self.assertRaises(ValueError):
            Denoiser()(torch.rand(1, 9, 2, 2))
        if not torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "unavailable"):
                choose_device("cuda")

    def test_training_saves_best_model_and_reduces_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            for i in range(5):
                image = np.full((12, 13, 3), 0.4, dtype=np.float32)
                arrays = {key: image.copy() for key in KEYS}
                arrays["clean"][:] = 0.7
                np.savez(data / f"scene{i:05d}.npz", **arrays)
            manifest = root / "splits.json"
            create_splits(data, manifest)
            args = parse_args([
                "--data", str(data), "--manifest", str(manifest),
                "--out", str(root / "run"), "--architecture", "cnn",
                "--device", "cpu", "--epochs", "8", "--width", "4",
                "--patch-size", "8", "--batch-size", "2", "--patches-per-scene", "2",
                "--dropout", "0", "--no-augment", "--lr", "0.01",
            ])
            # Test pixels would fail validation if training accidentally loaded them.
            split = json.loads(manifest.read_text())
            (data / split["test"][0]).write_bytes(b"not an npz")
            result = train(args)
            run = Path(args.out)
            with (run / "history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            self.assertLess(result["best_val_loss"], float(history[0]["val_loss"]))
            self.assertEqual(result["best_val_loss"], min(float(row["val_loss"]) for row in history))
            for name in ("best.pt", "last.pt", "config.json", "summary.json", "splits.json"):
                self.assertTrue((run / name).is_file())
            reloaded = load_model(run / "best.pt")
            checkpoint = torch.load(run / "best.pt", weights_only=True)
            direct = Denoiser(**checkpoint["model_config"])
            direct.load_state_dict(checkpoint["model_state"])
            direct.eval()
            inputs = torch.rand(1, 9, 9, 11)
            torch.testing.assert_close(reloaded(inputs), direct(inputs))
            with self.assertRaises(FileExistsError):
                train(args)
            # Large min_delta makes early stopping deterministic on this fixture.
            args.out = str(root / "early")
            args.min_delta, args.patience = 100.0, 1
            early = train(args)
            self.assertEqual(early["epochs_completed"], 2)
            self.assertTrue(early["stopped_early"])


if __name__ == "__main__":
    unittest.main()

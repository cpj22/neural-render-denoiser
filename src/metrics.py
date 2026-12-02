"""Evaluation metrics on float display RGB; training losses live in train.py."""

from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity


def tonemap(linear):
    """Fixed Reinhard compression and gamma 1/2.2; no exposure fitting/quantization."""
    linear = np.asarray(linear, dtype=np.float32)
    if not np.isfinite(linear).all():
        raise ValueError("Non-finite linear RGB pixels.")
    positive = np.maximum(linear, 0)
    return np.power(positive / (1 + positive), 1 / 2.2)


def validate_pair(prediction, reference):
    a, b = np.asarray(prediction), np.asarray(reference)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("Metrics require matching HWC RGB images.")
    if min(a.shape[:2]) < 7:
        raise ValueError("Evaluation images must be at least 7x7 for SSIM.")
    if not all(np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all() for x in (a, b)):
        raise ValueError("Metric images must be finite RGB in [0,1].")
    return a.astype(np.float64), b.astype(np.float64)


def image_scores(prediction, reference, perceptual=None):
    a, b = validate_pair(prediction, reference)
    # A documented finite cap keeps exact-match reports valid JSON/CSV.
    mse = float(np.mean((a - b)**2))
    scores = {
        "psnr": float(-10 * np.log10(max(mse, 1e-12))),
        "ssim": float(structural_similarity(b, a, data_range=1.0, channel_axis=-1,
                                             win_size=7, use_sample_covariance=True)),
        "lpips": None,
    }
    if perceptual is not None:
        scores["lpips"] = float(perceptual(prediction, reference))
    if any(value is not None and not np.isfinite(value) for value in scores.values()):
        raise ValueError("A metric returned a non-finite score.")
    return scores


class LPIPSMetric:
    """Pretrained calibrated LPIPS v0.1; never silently use random weights."""

    def __init__(self, device="cpu", net="alex", cache_dir="data/metric-cache"):
        if net not in ("alex", "squeeze"):
            raise ValueError("LPIPS net must be alex or squeeze.")
        import lpips
        self.device = torch.device(device)
        # Keep downloaded backbone weights inside the project, not the home folder.
        old_cache = torch.hub.get_dir()
        try:
            torch.hub.set_dir(str(Path(cache_dir).resolve()))
            self.model = lpips.LPIPS(net=net, version="0.1", verbose=False).to(device).eval()
        finally:
            torch.hub.set_dir(old_cache)
        self.model.requires_grad_(False)

    def __call__(self, prediction, reference):
        validate_pair(prediction, reference)
        if min(prediction.shape[:2]) < 64:
            raise ValueError("LPIPS requires at least 64x64 here; no hidden resizing is applied.")
        def tensor(image):
            array = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
            return torch.from_numpy(array).unsqueeze(0).to(self.device) * 2 - 1
        with torch.inference_mode():
            return self.model(tensor(prediction), tensor(reference)).item()

"""Non-learned baselines. OIDN is precomputed by the Blender renderer."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def gaussian_blur(noisy, sigma=1.0):
    """Filter linear radiance spatially, with reflect edges and no channel mixing."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be finite and positive.")
    noisy = np.asarray(noisy, dtype=np.float32)
    if noisy.ndim != 3 or noisy.shape[-1] != 3 or not np.isfinite(noisy).all():
        raise ValueError("Gaussian input must be finite HWC RGB.")
    return gaussian_filter(noisy, sigma=(sigma, sigma, 0), mode="reflect", truncate=3.0)

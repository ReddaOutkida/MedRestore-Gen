"""Référence classique non générative : filtre Non-Local Means (NLM)."""

from __future__ import annotations

import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma


def denoise_nlm(
    noisy_slice: np.ndarray,
    patch_size: int = 5,
    patch_distance: int = 6,
    h_factor: float = 0.8,
) -> np.ndarray:
    """Applique le filtre Non-Local Means sur une coupe CT normalisée dans [0, 1]."""
    img = np.asarray(noisy_slice, dtype=np.float32)
    sigma_est = float(estimate_sigma(img, channel_axis=None))
    h = max(h_factor * sigma_est, 1e-4)
    denoised = denoise_nl_means(
        img,
        h=h,
        fast_mode=True,
        patch_size=patch_size,
        patch_distance=patch_distance,
        channel_axis=None,
    )
    return np.clip(denoised, 0.0, 1.0).astype(np.float32)

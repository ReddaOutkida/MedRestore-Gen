"""Métriques de fidélité d'image (Phase 1 : PSNR et SSIM)."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> tuple[float, float]:
    """Calcule PSNR (dB) et SSIM entre une coupe prédite et la coupe propre FBP."""
    pred_f = np.clip(np.asarray(pred, dtype=np.float32), 0.0, data_range)
    target_f = np.clip(np.asarray(target, dtype=np.float32), 0.0, data_range)
    psnr = float(peak_signal_noise_ratio(target_f, pred_f, data_range=data_range))
    ssim = float(structural_similarity(target_f, pred_f, data_range=data_range))
    return psnr, ssim

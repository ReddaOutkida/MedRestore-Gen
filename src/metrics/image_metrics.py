"""Métriques de fidélité d'image (Phase 1 : PSNR et SSIM, image entière et masque du corps)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.measure import label
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_body_mask(clean_slice: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Extrait le masque du corps (tissus + poumons remplis) depuis la référence propre.

    Sur des images normalisées dans [0, 1] depuis [-1000, 1000] HU, threshold=0.05
    correspond à -900 HU. On conserve la plus grande composante connexe (exclut
    la table d'examen éventuelle) et on remplit les cavités pulmonaires.
    """
    binary = np.asarray(clean_slice, dtype=np.float32) > threshold
    if not np.any(binary):
        return np.ones_like(binary, dtype=bool)
    labeled = label(binary)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest = labeled == int(np.argmax(counts))
    return binary_fill_holes(largest)


def compute_psnr_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> tuple[float, float]:
    """Calcule PSNR (dB) et SSIM sur l'image entière (data_range=1.0)."""
    pred_f = np.clip(np.asarray(pred, dtype=np.float32), 0.0, data_range)
    target_f = np.clip(np.asarray(target, dtype=np.float32), 0.0, data_range)
    psnr = float(peak_signal_noise_ratio(target_f, pred_f, data_range=data_range))
    ssim = float(structural_similarity(target_f, pred_f, data_range=data_range))
    return psnr, ssim


def compute_metrics_with_body_mask(
    pred: np.ndarray,
    target: np.ndarray,
    body_mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> dict[str, float]:
    """Calcule PSNR et SSIM sur l'image entière ET sur le masque du corps."""
    pred_f = np.clip(np.asarray(pred, dtype=np.float32), 0.0, data_range)
    target_f = np.clip(np.asarray(target, dtype=np.float32), 0.0, data_range)
    if body_mask is None:
        body_mask = compute_body_mask(target_f)

    psnr_full = float(peak_signal_noise_ratio(target_f, pred_f, data_range=data_range))
    ssim_full, ssim_map = structural_similarity(target_f, pred_f, data_range=data_range, full=True)

    mse_body = float(np.mean((pred_f[body_mask] - target_f[body_mask]) ** 2))
    psnr_body = float(10.0 * np.log10((data_range**2) / max(mse_body, 1e-12)))
    ssim_body = float(np.mean(ssim_map[body_mask]))

    return {
        "psnr_full": psnr_full,
        "ssim_full": float(ssim_full),
        "psnr_body": psnr_body,
        "ssim_body": ssim_body,
    }

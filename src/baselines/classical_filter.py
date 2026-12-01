"""Référence classique non générative : filtre Non-Local Means (NLM) réglé sur validation."""

from __future__ import annotations

import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma

from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask


def denoise_nlm(
    noisy_slice: np.ndarray,
    patch_size: int = 5,
    patch_distance: int = 6,
    h_factor: float = 0.8,
    sigma_est: float | None = None,
) -> np.ndarray:
    """Applique le filtre Non-Local Means sur une coupe CT normalisée dans [0, 1]."""
    img = np.asarray(noisy_slice, dtype=np.float32)
    if sigma_est is None:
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


def tune_nlm_h_factor(
    slices_by_dose: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    h_grid: tuple[float, ...] = (0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0),
) -> tuple[dict[str, float], list[dict]]:
    """Sélectionne sur validation le meilleur h_factor par dose (maximise PSNR_body)."""
    best_h: dict[str, float] = {}
    logs: list[dict] = []

    for dose, pairs in slices_by_dose.items():
        cached = [
            (
                noisy,
                clean,
                compute_body_mask(clean),
                float(estimate_sigma(noisy, channel_axis=None)),
            )
            for noisy, clean in pairs
        ]
        best_score = -1.0
        best_val = h_grid[0]
        for h_factor in h_grid:
            psnr_fulls, psnr_bodies, ssim_bodies = [], [], []
            for noisy, clean, mask, sig in cached:
                den = denoise_nlm(noisy, h_factor=h_factor, sigma_est=sig)
                m = compute_metrics_with_body_mask(den, clean, body_mask=mask)
                psnr_fulls.append(m["psnr_full"])
                psnr_bodies.append(m["psnr_body"])
                ssim_bodies.append(m["ssim_body"])

            mean_full = float(np.mean(psnr_fulls))
            mean_body = float(np.mean(psnr_bodies))
            mean_ssim_body = float(np.mean(ssim_bodies))
            logs.append(
                {
                    "dose": dose,
                    "h_factor": h_factor,
                    "psnr_full_mean": round(mean_full, 4),
                    "psnr_body_mean": round(mean_body, 4),
                    "ssim_body_mean": round(mean_ssim_body, 4),
                }
            )
            if mean_body > best_score:
                best_score = mean_body
                best_val = h_factor
        best_h[dose] = best_val

    return best_h, logs

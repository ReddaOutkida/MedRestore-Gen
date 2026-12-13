"""Métriques de contours (Canny, distinct de Sobel) et bootstrap par patient (Phase 3)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.feature import canny


def extract_canny_edges(
    img_01: np.ndarray,
    sigma: float = 1.2,
    low_threshold: float = 0.08,
    high_threshold: float = 0.20,
    body_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extrait les contours binaires avec le détecteur de Canny (distinct de Sobel).

    Les seuils sont appliqués sur l'image complète [0, 1] avant masquage éventuel
    par body_mask pour éviter de créer des contours artificiels sur le bord du masque.
    """
    img_f = np.clip(np.asarray(img_01, dtype=np.float32), 0.0, 1.0)
    edges = canny(
        img_f,
        sigma=sigma,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )
    if body_mask is not None:
        edges = edges & np.asarray(body_mask, dtype=bool)
    return edges


def calibrate_canny_on_val(
    clean_slices: list[np.ndarray],
    body_masks: list[np.ndarray],
    sigma: float = 1.2,
    candidates: tuple[tuple[float, float], ...] = ((0.05, 0.15), (0.08, 0.20), (0.10, 0.25)),
    tolerance_d: int = 2,
) -> dict:
    """Calibre les seuils Canny uniquement sur les coupes propres de validation.

    Retient le couple produisant une densité de contours anatomiques réaliste
    (proche de 4-8 % des pixels du corps) avant toute ouverture du jeu de test.
    """
    target_density = 0.06
    best_pair = candidates[1]
    best_diff = float("inf")
    logs = []
    for low_t, high_t in candidates:
        densities = []
        for sl, m in zip(clean_slices, body_masks):
            e = extract_canny_edges(sl, sigma=sigma, low_threshold=low_t, high_threshold=high_t, body_mask=m)
            densities.append(float(e.sum()) / max(float(m.sum()), 1.0))
        mean_dens = float(np.mean(densities))
        logs.append({"low_threshold": low_t, "high_threshold": high_t, "edge_density_body": round(mean_dens, 4)})
        diff = abs(mean_dens - target_density)
        if diff < best_diff:
            best_diff = diff
            best_pair = (low_t, high_t)

    return {
        "sigma": sigma,
        "low_threshold": best_pair[0],
        "high_threshold": best_pair[1],
        "tolerance_d": int(tolerance_d),
        "val_calibration_logs": logs,
    }


def compute_contour_metrics(
    pred_01: np.ndarray,
    target_01: np.ndarray,
    body_mask: np.ndarray | None = None,
    sigma: float = 1.2,
    low_threshold: float = 0.08,
    high_threshold: float = 0.20,
    tolerance_d: int = 2,
) -> dict[str, float]:
    """Calcule erreur de contours, taux de faux contours (hallucinations) et F1 de contours.

    - false_contour_rate : fraction des contours prédits situés à distance > d de tout
      contour de référence (mesure opérationnelle d'hallucination structurelle).
    - contour_error_px : distance symétrique moyenne (Chamfer, en pixels) entre les
      contours prédits et les contours de référence.
    - contour_f1 : score F1 à la tolérance spatiale d pixels.
    """
    e_pred = extract_canny_edges(
        pred_01, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold, body_mask=body_mask
    )
    e_ref = extract_canny_edges(
        target_01, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold, body_mask=body_mask
    )

    n_pred = int(e_pred.sum())
    n_ref = int(e_ref.sum())

    if n_pred == 0 and n_ref == 0:
        return {"false_contour_rate": 0.0, "missed_contour_rate": 0.0, "contour_error_px": 0.0, "contour_f1": 1.0}
    if n_pred == 0:
        return {"false_contour_rate": 0.0, "missed_contour_rate": 1.0, "contour_error_px": 10.0, "contour_f1": 0.0}
    if n_ref == 0:
        return {"false_contour_rate": 1.0, "missed_contour_rate": 0.0, "contour_error_px": 10.0, "contour_f1": 0.0}

    dist_to_ref = distance_transform_edt(~e_ref)
    dist_to_pred = distance_transform_edt(~e_pred)

    d_pred = dist_to_ref[e_pred]
    d_ref = dist_to_pred[e_ref]

    false_contour_rate = float(np.mean(d_pred > tolerance_d))
    missed_contour_rate = float(np.mean(d_ref > tolerance_d))
    precision = 1.0 - false_contour_rate
    recall = 1.0 - missed_contour_rate
    contour_f1 = float(2.0 * precision * recall / max(precision + recall, 1e-8))
    contour_error_px = float(0.5 * (np.mean(d_pred) + np.mean(d_ref)))

    return {
        "false_contour_rate": false_contour_rate,
        "missed_contour_rate": missed_contour_rate,
        "contour_error_px": contour_error_px,
        "contour_f1": contour_f1,
    }


def patient_bootstrap_ci(
    patient_values: list[float] | np.ndarray,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Intervalle de confiance par bootstrap au niveau patient (n patients indépendants)."""
    arr = np.asarray(patient_values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("patient_values ne peut pas être vide")
    mean_obs = float(np.mean(arr))
    if n == 1:
        return mean_obs, mean_obs, mean_obs

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_obs, low, high

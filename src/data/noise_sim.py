"""Simulation de CT faible dose : Radon + bruit de Poisson + FBP (propre et bruitée)."""

from __future__ import annotations

import numpy as np
from skimage.transform import iradon, radon


def simulate_low_dose_pair(
    img_01: np.ndarray,
    doses_i0: dict[str, float],
    num_angles: int = 180,
    mu_scale: float = 0.02,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Simule les coupes bruitées à plusieurs doses I0 et la référence propre FBP.

    La cible propre est la FBP du sinogramme sans bruit afin d'éviter que le modèle
    n'apprenne à corriger les artefacts intrinsèques de l'algorithme FBP.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    img = np.clip(np.asarray(img_01, dtype=np.float32), 0.0, 1.0)
    out_size = img.shape[0]
    mu = img * float(mu_scale)
    theta = np.linspace(0.0, 180.0, num_angles, endpoint=False)

    sino_clean = radon(mu, theta=theta, circle=False)
    clean_fbp = iradon(
        sino_clean,
        theta=theta,
        filter_name="ramp",
        circle=False,
        output_size=out_size,
    )
    clean_fbp = np.clip(clean_fbp / float(mu_scale), 0.0, 1.0).astype(np.float32)

    noisy_dict: dict[str, np.ndarray] = {}
    sino_pos = np.clip(sino_clean, 0.0, None)
    for dose_name, i0 in doses_i0.items():
        i0_f = float(i0)
        expected_photons = i0_f * np.exp(-sino_pos)
        photon_counts = rng.poisson(expected_photons)
        sino_noisy = -np.log(np.maximum(photon_counts, 1.0) / i0_f)
        noisy_fbp = iradon(
            sino_noisy,
            theta=theta,
            filter_name="ramp",
            circle=False,
            output_size=out_size,
        )
        noisy_dict[dose_name] = np.clip(noisy_fbp / float(mu_scale), 0.0, 1.0).astype(np.float32)

    return clean_fbp, noisy_dict

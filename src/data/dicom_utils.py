"""Lecture des séries DICOM CT, conversion HU, sélection des coupes utiles et normalisation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from skimage.transform import resize

if TYPE_CHECKING:
    import pydicom


def _slice_sort_key(ds: "pydicom.dataset.FileDataset", path: Path) -> tuple[int, float, str]:
    """Clé de tri spatial : ImagePositionPatient[2] si présent, sinon InstanceNumber."""
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is not None and len(ipp) == 3:
        return (0, float(ipp[2]), path.name)
    inst = getattr(ds, "InstanceNumber", None)
    if inst is not None:
        return (1, float(inst), path.name)
    return (2, 0.0, path.name)


def load_series_hu(series_dir: str | Path) -> list[np.ndarray]:
    """Lit les fichiers DICOM d'une série, les trie spatialement et convertit en HU."""
    import pydicom

    series_path = Path(series_dir)
    dcm_files = sorted(series_path.rglob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"Aucun fichier .dcm trouvé dans {series_path}")

    loaded: list[tuple[tuple[int, float, str], pydicom.dataset.FileDataset]] = []
    for f in dcm_files:
        ds = pydicom.dcmread(f)
        if not hasattr(ds, "pixel_array"):
            continue
        loaded.append((_slice_sort_key(ds, f), ds))

    loaded.sort(key=lambda item: item[0])

    hu_slices: list[np.ndarray] = []
    for _, ds in loaded:
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = ds.pixel_array.astype(np.float32) * slope + intercept
        hu_slices.append(hu)
    return hu_slices


def window_and_normalize_hu(
    hu_slice: np.ndarray,
    hu_min: float = -1000.0,
    hu_max: float = 1000.0,
) -> np.ndarray:
    """Applique un fenêtrage HU fixe [hu_min, hu_max] puis normalise dans [0, 1]."""
    clipped = np.clip(hu_slice, hu_min, hu_max)
    norm = (clipped - hu_min) / (hu_max - hu_min)
    return norm.astype(np.float32)


def select_useful_slices(
    hu_slices: list[np.ndarray],
    min_slices: int = 30,
    max_slices: int = 40,
    min_tissue_fraction: float = 0.15,
    tissue_hu_threshold: float = -900.0,
) -> list[np.ndarray]:
    """Retient 30 à 40 coupes utiles représentatives (écarte les coupes quasi vides)."""
    valid: list[np.ndarray] = []
    for sl in hu_slices:
        body_frac = float(np.mean((sl > tissue_hu_threshold) & (sl < 2000.0)))
        if body_frac >= min_tissue_fraction and float(np.std(np.clip(sl, -1000.0, 1000.0))) > 20.0:
            valid.append(sl)

    # Repli doux si un patient a moins de min_slices coupes avec le seuil strict
    if len(valid) < min_slices:
        scored = sorted(
            hu_slices,
            key=lambda s: float(np.mean((s > tissue_hu_threshold) & (s < 2000.0))),
            reverse=True,
        )
        valid = scored[: min(max_slices, len(scored))]

    if len(valid) > max_slices:
        indices = np.linspace(0, len(valid) - 1, max_slices, dtype=int)
        valid = [valid[i] for i in indices]

    return valid


def preprocess_slice(
    hu_slice: np.ndarray,
    image_size: int = 256,
    hu_min: float = -1000.0,
    hu_max: float = 1000.0,
) -> np.ndarray:
    """Fenêtrage HU -> normalisation [0, 1] -> rééchantillonnage image_size x image_size."""
    norm = window_and_normalize_hu(hu_slice, hu_min=hu_min, hu_max=hu_max)
    if norm.shape != (image_size, image_size):
        norm = resize(
            norm,
            (image_size, image_size),
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        )
    return np.clip(norm, 0.0, 1.0).astype(np.float32)

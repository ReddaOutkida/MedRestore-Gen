"""Dataset PyTorch pour coupes et patchs CT depuis le cache .npz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CTDenoisingDataset(Dataset):
    """Charge les paires (bruitée, propre) pré-calculées en .npz.

    - En entraînement (is_train=True) : retourne des recadrages aléatoires patch_size x patch_size.
    - En validation / test (is_train=False) : retourne les coupes entières 256 x 256.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        dose_levels: tuple[str, ...] | list[str] = ("moderate", "low"),
        patch_size: int = 128,
        is_train: bool = True,
        max_patients: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.split = split
        self.dose_levels = list(dose_levels)
        self.patch_size = patch_size
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

        split_dir = Path(cache_dir) / split
        npz_files = sorted(split_dir.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"Aucun fichier .npz trouvé dans {split_dir}")
        if max_patients is not None:
            npz_files = npz_files[:max_patients]

        self.samples: list[tuple[np.ndarray, np.ndarray, str, int, str]] = []
        for path in npz_files:
            patient_id = path.stem
            with np.load(path) as data:
                clean_vol = data["clean"].astype(np.float32)
                for dose in self.dose_levels:
                    noisy_vol = data[f"noisy_{dose}"].astype(np.float32)
                    for slice_idx in range(clean_vol.shape[0]):
                        self.samples.append(
                            (noisy_vol[slice_idx], clean_vol[slice_idx], patient_id, slice_idx, dose)
                        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        noisy, clean, patient_id, slice_idx, dose = self.samples[idx]

        if self.is_train and self.patch_size < clean.shape[0]:
            h, w = clean.shape
            ps = self.patch_size
            top = int(self.rng.integers(0, h - ps + 1))
            left = int(self.rng.integers(0, w - ps + 1))
            noisy = noisy[top : top + ps, left : left + ps]
            clean = clean[top : top + ps, left : left + ps]

        noisy_t = torch.from_numpy(noisy.copy()).unsqueeze(0)
        clean_t = torch.from_numpy(clean.copy()).unsqueeze(0)
        meta = {"patient_id": patient_id, "slice_idx": slice_idx, "dose": dose}
        return noisy_t, clean_t, meta

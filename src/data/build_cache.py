"""Pré-calcul et mise en cache (.npz) des paires propre/bruitées par patient."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.data.dicom_utils import load_series_hu, preprocess_slice, select_useful_slices
from src.data.noise_sim import simulate_low_dose_pair
from src.data.splits import load_splits


def _find_series_dir(raw_root: Path, patient_id: str, series_uid: str) -> Path:
    """Localise le dossier contenant les DICOM d'une série (structure idc-index ou plate)."""
    candidates = [
        p.parent
        for p in raw_root.rglob("*.dcm")
        if series_uid in str(p) or patient_id in str(p)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Aucun DICOM trouvé pour {patient_id} ({series_uid}) sous {raw_root}"
        )
    # Préférer le dossier correspondant exactement au SeriesInstanceUID si présent
    exact = [d for d in set(candidates) if series_uid in str(d)]
    return sorted(exact)[0] if exact else sorted(set(candidates))[0]


def _process_one_patient(args: tuple) -> tuple[str, str, int]:
    patient_id, series_uid, split, raw_root, out_dir, cfg, patient_idx = args
    out_path = Path(out_dir) / split / f"{patient_id}.npz"
    if out_path.exists():
        with np.load(out_path) as data:
            return patient_id, split, int(data["clean"].shape[0])

    series_dir = _find_series_dir(Path(raw_root), patient_id, series_uid)
    prep_cfg = cfg["preprocessing"]
    noise_cfg = cfg["noise_simulation"]

    hu_slices = load_series_hu(series_dir)
    useful = select_useful_slices(
        hu_slices,
        min_slices=int(prep_cfg["slices_per_patient_min"]),
        max_slices=int(prep_cfg["slices_per_patient_max"]),
        min_tissue_fraction=float(prep_cfg["min_tissue_fraction"]),
    )

    doses_i0 = {k: float(v["I0"]) for k, v in noise_cfg["doses"].items()}
    rng = np.random.default_rng(int(noise_cfg["seed"]) + patient_idx)

    clean_list: list[np.ndarray] = []
    noisy_lists: dict[str, list[np.ndarray]] = {k: [] for k in doses_i0}

    for hu in useful:
        img_01 = preprocess_slice(
            hu,
            image_size=int(prep_cfg["image_size"]),
            hu_min=float(prep_cfg["hu_min"]),
            hu_max=float(prep_cfg["hu_max"]),
        )
        clean_fbp, noisy_map = simulate_low_dose_pair(
            img_01,
            doses_i0=doses_i0,
            num_angles=int(noise_cfg["num_angles"]),
            mu_scale=float(noise_cfg["mu_scale"]),
            rng=rng,
        )
        clean_list.append(clean_fbp)
        for dose_name, arr in noisy_map.items():
            noisy_lists[dose_name].append(arr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"clean": np.stack(clean_list, axis=0)}
    for dose_name, arrs in noisy_lists.items():
        save_kwargs[f"noisy_{dose_name}"] = np.stack(arrs, axis=0)
    np.savez_compressed(out_path, **save_kwargs)
    return patient_id, split, len(clean_list)


def build_cache(
    config_path: str | Path,
    raw_dir: str | Path,
    cache_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val"),
    workers: int = 2,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    splits_df = load_splits(cfg["splits"]["splits_csv"])
    subset = splits_df[splits_df["split"].isin(splits)].reset_index(drop=True)

    tasks = [
        (
            row["PatientID"],
            row["SeriesInstanceUID"],
            row["split"],
            str(raw_dir),
            str(cache_dir),
            cfg,
            idx,
        )
        for idx, row in subset.iterrows()
    ]

    if workers <= 1:
        for t in tqdm(tasks, desc="Cache .npz"):
            pid, sp, n_slices = _process_one_patient(t)
            print(f"[{sp}] {pid}: {n_slices} coupes mises en cache")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_process_one_patient, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Cache .npz"):
                pid, sp, n_slices = fut.result()
                print(f"[{sp}] {pid}: {n_slices} coupes mises en cache")


def main() -> None:
    parser = argparse.ArgumentParser(description="Construire le cache .npz des paires CT.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    build_cache(
        config_path=args.config,
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        splits=tuple(args.splits),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

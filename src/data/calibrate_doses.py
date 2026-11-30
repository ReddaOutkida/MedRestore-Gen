"""Calibration rapide de I0 sur 2 coupes réelles de la partition train (jamais test)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.data.build_cache import _find_series_dir
from src.data.dicom_utils import load_series_hu, preprocess_slice, select_useful_slices
from src.data.noise_sim import simulate_low_dose_pair
from src.data.splits import load_splits
from src.metrics.image_metrics import compute_psnr_ssim


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrer I0 sur un patient train.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--i0-grid", nargs="+", type=float, default=[5e4, 3e4, 1e4, 5e3, 2e3])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_df = load_splits(cfg["splits"]["splits_csv"], split_name="train")
    row = train_df.iloc[0]
    series_dir = _find_series_dir(Path(args.raw_dir), row["PatientID"], row["SeriesInstanceUID"])

    prep_cfg = cfg["preprocessing"]
    noise_cfg = cfg["noise_simulation"]
    useful = select_useful_slices(load_series_hu(series_dir), min_slices=10, max_slices=20)
    sl = preprocess_slice(
        useful[len(useful) // 2],
        image_size=int(prep_cfg["image_size"]),
        hu_min=float(prep_cfg["hu_min"]),
        hu_max=float(prep_cfg["hu_max"]),
    )

    doses = {f"{val:.0e}": val for val in args.i0_grid}
    clean_fbp, noisy_map = simulate_low_dose_pair(
        sl,
        doses_i0=doses,
        num_angles=int(noise_cfg["num_angles"]),
        mu_scale=float(noise_cfg["mu_scale"]),
        rng=np.random.default_rng(int(noise_cfg["seed"])),
    )

    print(f"Calibration sur patient train {row['PatientID']} (coupe centrale) :")
    for label, noisy in noisy_map.items():
        p, s = compute_psnr_ssim(noisy, clean_fbp)
        print(f"  I0={label} -> PSNR={p:.2f} dB, SSIM={s:.4f}")


if __name__ == "__main__":
    main()

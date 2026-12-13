"""Export des coupes CT originales, dégradées et générées en PNG + manifest.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

from src.baselines.classical_filter import denoise_nlm
from src.eval_phase2 import _load_diffusion_from_ckpt, _load_l1_from_ckpt, _run_ddim_on_volume
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask
from src.models.unet import SharedUNet


def _save_gray_png(arr_01: np.ndarray, out_path: Path) -> None:
    """Sauvegarde une coupe 2D normalisée [0, 1] en PNG niveaux de gris 8 bits."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_u8 = np.rint(np.clip(arr_01, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(img_u8).save(out_path, optimize=True)


@torch.no_grad()
def _predict_l1_volume(
    model: SharedUNet,
    noisy_vol: np.ndarray,
    device: torch.device,
    batch_size: int = 24,
) -> np.ndarray:
    """Infère un volume entier avec le modèle de régression directe U-Net L1."""
    batches: list[np.ndarray] = []
    for start in range(0, noisy_vol.shape[0], batch_size):
        batch = torch.from_numpy(noisy_vol[start : start + batch_size]).unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = torch.clamp(model(batch), 0.0, 1.0)
        batches.append(pred.float().squeeze(1).cpu().numpy())
    return np.concatenate(batches, axis=0)


def _export_split_images(
    split: str,
    npz_files: list[Path],
    doses: list[str],
    out_dir: Path,
    predictors: dict[str, Callable[[np.ndarray], np.ndarray]],
    export_generated: bool,
) -> list[dict]:
    """Exporte les coupes originales, bruitées et (optionnellement) générées d'un split."""
    records: list[dict] = []
    orig_dir = out_dir / "dataset_original"
    gen_dir = out_dir / "dataset_generated"

    for p_idx, npz_path in enumerate(npz_files):
        pid = npz_path.stem
        print(f"[Export {split}] Patient {pid} ({p_idx + 1}/{len(npz_files)})...", flush=True)
        with np.load(npz_path) as data:
            clean_vol = data["clean"].astype(np.float32)
            noisy_map = {d: data[f"noisy_{d}"].astype(np.float32) for d in doses if f"noisy_{d}" in data}

        masks = [compute_body_mask(clean_vol[i]) for i in range(clean_vol.shape[0])]

        for idx in range(clean_vol.shape[0]):
            clean_rel = Path("dataset_original") / "clean" / split / f"{pid}_slice_{idx:03d}.png"
            _save_gray_png(clean_vol[idx], out_dir / clean_rel)

        for dose, noisy_vol in noisy_map.items():
            for idx in range(noisy_vol.shape[0]):
                clean_rel = Path("dataset_original") / "clean" / split / f"{pid}_slice_{idx:03d}.png"
                noisy_rel = Path("dataset_original") / f"noisy_{dose}" / split / f"{pid}_slice_{idx:03d}.png"
                _save_gray_png(noisy_vol[idx], out_dir / noisy_rel)

                if not export_generated:
                    records.append({
                        "split": split,
                        "patient_id": pid,
                        "slice_idx": idx,
                        "dose": dose,
                        "method": "noisy_input",
                        "image_path": noisy_rel.as_posix(),
                        "clean_path": clean_rel.as_posix(),
                        "noisy_path": noisy_rel.as_posix(),
                        "psnr_body": None,
                        "ssim_body": None,
                    })

            if not export_generated:
                continue

            for method_name, fn in predictors.items():
                pred_vol = fn(noisy_vol)
                for idx in range(pred_vol.shape[0]):
                    clean_rel = Path("dataset_original") / "clean" / split / f"{pid}_slice_{idx:03d}.png"
                    noisy_rel = Path("dataset_original") / f"noisy_{dose}" / split / f"{pid}_slice_{idx:03d}.png"
                    gen_rel = Path("dataset_generated") / method_name / dose / split / f"{pid}_slice_{idx:03d}.png"
                    _save_gray_png(pred_vol[idx], out_dir / gen_rel)
                    metrics = compute_metrics_with_body_mask(pred_vol[idx], clean_vol[idx], body_mask=masks[idx])
                    records.append({
                        "split": split,
                        "patient_id": pid,
                        "slice_idx": idx,
                        "dose": dose,
                        "method": method_name,
                        "image_path": gen_rel.as_posix(),
                        "clean_path": clean_rel.as_posix(),
                        "noisy_path": noisy_rel.as_posix(),
                        "psnr_body": round(metrics["psnr_body"], 4),
                        "ssim_body": round(metrics["ssim_body"], 4),
                    })
    return records


def export_datasets(
    config_path: str | Path,
    cache_dir_override: str | None = None,
    output_dir: str | Path = "outputs/exported_datasets",
    original_splits: tuple[str, ...] = ("train", "val", "test"),
    generated_splits: tuple[str, ...] = ("test",),
    ckpt_l1: str | Path | None = None,
    ckpt_a: str | Path | None = None,
    ckpt_b: str | Path | None = None,
    ckpt_c: str | Path | None = None,
    include_nlm: bool = True,
    nlm_h_factor: float = 2.0,
    ddim_steps: int = 50,
) -> Path:
    """Exporte dataset_original, dataset_generated et manifest.csv à partir du cache .npz."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir_override if cache_dir_override is not None else cfg["data"]["cache_dir"])
    doses = list(cfg["data"]["dose_levels"])
    seed = int(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictors: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    if include_nlm:
        predictors[f"nlm_h{nlm_h_factor}"] = lambda vol, h=nlm_h_factor: np.stack(
            [denoise_nlm(vol[i], h_factor=h) for i in range(vol.shape[0])], axis=0
        )

    if ckpt_l1 is not None and str(ckpt_l1).strip():
        model_l1 = _load_l1_from_ckpt(Path(ckpt_l1), cfg, device)
        predictors["unet_l1"] = lambda vol, m=model_l1: _predict_l1_volume(m, vol, device)

    for variant, ckpt_path in [("A", ckpt_a), ("B", ckpt_b), ("C", ckpt_c)]:
        if ckpt_path is not None and str(ckpt_path).strip():
            diff = _load_diffusion_from_ckpt(Path(ckpt_path), cfg, variant, device)
            predictors[f"ddpm_{variant.lower()}_ddim{ddim_steps}"] = (
                lambda vol, d=diff: _run_ddim_on_volume(d, vol, num_steps=ddim_steps, device=device, seed=seed)
            )

    all_splits = list(dict.fromkeys(list(original_splits) + list(generated_splits)))
    all_records: list[dict] = []
    for split in all_splits:
        split_dir = cache_dir / split
        npz_files = sorted(split_dir.glob("*.npz")) if split_dir.exists() else []
        if not npz_files:
            print(f"[Info] Split '{split}' absent dans {cache_dir}, ignoré.", flush=True)
            continue
        recs = _export_split_images(
            split=split,
            npz_files=npz_files,
            doses=doses,
            out_dir=out_dir,
            predictors=predictors,
            export_generated=(split in generated_splits and bool(predictors)),
        )
        all_records.extend(recs)

    if not all_records:
        raise FileNotFoundError(f"Aucun fichier .npz exploitable trouvé dans {cache_dir}")

    manifest_df = pd.DataFrame(all_records)
    manifest_path = out_dir / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary_lines = [
        "# MedRestore Gen — Datasets Original & Généré",
        "",
        f"- `dataset_original/` : coupes `256x256` PNG (8 bits, fenêtrage `[-1000, 1000] HU -> [0, 1]`) issues du cache FBP sans bruit (`clean/`) et des deux simulations Radon--Poisson (`noisy_moderate/`, `noisy_low/`).",
        f"- `dataset_generated/` : coupes restaurées sur les splits `{list(generated_splits)}` par les méthodes : `{list(predictors.keys())}`.",
        f"- `manifest.csv` : index complet ({len(manifest_df)} lignes) reliant chaque coupe au patient, à la dose et aux scores `psnr_body` / `ssim_body`.",
    ]
    (out_dir / "DATASET_README.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Export terminé : {len(manifest_df)} entrées enregistrées dans {manifest_path}", flush=True)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporter dataset original et dataset généré (PNG + CSV).")
    parser.add_argument("--config", default="configs/train_diffusion.yaml")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/exported_datasets")
    parser.add_argument("--original-splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--generated-splits", nargs="+", default=["test"])
    parser.add_argument("--ckpt-l1", default=None)
    parser.add_argument("--ckpt-a", default=None)
    parser.add_argument("--ckpt-b", default=None)
    parser.add_argument("--ckpt-c", default=None)
    parser.add_argument("--no-nlm", action="store_true")
    parser.add_argument("--nlm-h", type=float, default=2.0)
    parser.add_argument("--ddim-steps", type=int, default=50)
    args = parser.parse_args()

    export_datasets(
        config_path=args.config,
        cache_dir_override=args.cache_dir,
        output_dir=args.output_dir,
        original_splits=tuple(args.original_splits),
        generated_splits=tuple(args.generated_splits),
        ckpt_l1=args.ckpt_l1,
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        ckpt_c=args.ckpt_c,
        include_nlm=not args.no_nlm,
        nlm_h_factor=args.nlm_h,
        ddim_steps=args.ddim_steps,
    )


if __name__ == "__main__":
    main()

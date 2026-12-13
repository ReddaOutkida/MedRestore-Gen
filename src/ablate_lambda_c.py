"""Mini-ablation de lambda pour la variante C (contrainte de contours Sobel) sur validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.eval_phase2 import _load_diffusion_from_ckpt, _run_ddim_on_volume
from src.metrics.contour_metrics import calibrate_canny_on_val, compute_contour_metrics
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask
from src.train_diffusion import train_diffusion


def run_lambda_ablation(
    config_path: str | Path,
    cache_dir_override: str | None = None,
    output_dir: str | Path = "outputs/phase3",
    train_full: bool = False,
    fast_dev_run: bool = False,
) -> float:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir_override if cache_dir_override is not None else cfg["data"]["cache_dir"]
    val_dir = Path(cache_dir) / "val"
    npz_files = sorted(val_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Aucun fichier .npz dans {val_dir}")

    diff_cfg = cfg["diffusion"]
    lambda_grid = [float(x) for x in diff_cfg.get("lambda_ablation_grid", [0.05, 0.2, 0.5])]
    ablation_epochs = 1 if fast_dev_run else int(diff_cfg.get("ablation_epochs", 15))
    seed = int(cfg["seed"])
    doses = list(cfg["data"]["dose_levels"])
    eval_steps = 5 if fast_dev_run else 25

    # Charger un sous-ensemble stratifié de validation (10 coupes/patient) et calibrer Canny sur val
    val_subset: list[tuple[str, np.ndarray, dict[str, np.ndarray], list[np.ndarray]]] = []
    all_clean_for_canny, all_masks_for_canny = [], []
    for path in npz_files:
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            idx = np.linspace(0, clean_vol.shape[0] - 1, min(10, clean_vol.shape[0]), dtype=int)
            clean_sub = clean_vol[idx]
            noisy_sub = {d: data[f"noisy_{d}"].astype(np.float32)[idx] for d in doses}
            masks_sub = [compute_body_mask(clean_sub[i]) for i in range(clean_sub.shape[0])]
            val_subset.append((path.stem, clean_sub, noisy_sub, masks_sub))
            all_clean_for_canny.extend([clean_sub[i] for i in range(clean_sub.shape[0])])
            all_masks_for_canny.extend(masks_sub)

    canny_params = calibrate_canny_on_val(all_clean_for_canny, all_masks_for_canny)
    with open(out_dir / "canny_params_val.json", "w", encoding="utf-8") as f:
        json.dump(canny_params, f, indent=2)
    print("Seuils Canny calibrés sur validation :", canny_params, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records: list[dict] = []

    for lam in lambda_grid:
        print(f"\n=== Mini-ablation Variante C : lambda={lam} ({ablation_epochs} époques) ===", flush=True)
        ckpt_path = train_diffusion(
            config_path=config_path,
            variant="C",
            fast_dev_run=fast_dev_run,
            seed_override=seed,
            cache_dir_override=cache_dir,
            lambda_edge_override=lam,
            epochs_override=ablation_epochs,
            run_name_override=f"ablation_C_lam_{lam:g}_seed_{seed}",
        )
        diff_c = _load_diffusion_from_ckpt(ckpt_path, cfg, "C", device)
        for pid, clean_sub, noisy_sub, masks_sub in val_subset:
            for dose in doses:
                pred_sub = _run_ddim_on_volume(diff_c, noisy_sub[dose], num_steps=eval_steps, device=device, seed=seed)
                for i in range(clean_sub.shape[0]):
                    m_img = compute_metrics_with_body_mask(pred_sub[i], clean_sub[i], body_mask=masks_sub[i])
                    m_cnt = compute_contour_metrics(
                        pred_sub[i],
                        clean_sub[i],
                        body_mask=masks_sub[i],
                        sigma=canny_params["sigma"],
                        low_threshold=canny_params["low_threshold"],
                        high_threshold=canny_params["high_threshold"],
                        tolerance_d=canny_params["tolerance_d"],
                    )
                    records.append({"lambda": lam, "patient": pid, "dose": dose, **m_img, **m_cnt})

    df = pd.DataFrame(records)
    summary = (
        df.groupby("lambda")[
            ["psnr_body", "ssim_body", "false_contour_rate", "contour_error_px", "contour_f1"]
        ]
        .mean()
        .round(4)
    )
    summary["score_composite"] = (summary["ssim_body"] + summary["contour_f1"] - 0.5 * summary["false_contour_rate"]).round(4)
    summary.to_csv(out_dir / "lambda_ablation_val.csv")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n=== Résultats Mini-Ablation lambda sur validation ===")
    print(summary)

    best_lambda = float(summary["score_composite"].idxmax())
    with open(out_dir / "best_lambda_c.json", "w", encoding="utf-8") as f:
        json.dump({"best_lambda": best_lambda}, f, indent=2)
    print(f"\nMeilleur lambda retenu sur validation : {best_lambda}", flush=True)

    # Figure d'ablation
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lams = summary.index.to_numpy()
    axes[0].plot(lams, summary["psnr_body"], "o-", label="PSNR corps (dB)")
    axes[0].set_xlabel(r"$\lambda$ (contrainte Sobel)")
    axes[0].set_ylabel("PSNR corps (dB)")
    axes[0].set_title("Fidélité vs $\\lambda$ (validation)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(lams, summary["false_contour_rate"] * 100.0, "s-", color="crimson", label="Faux contours (%)")
    axes[1].set_xlabel(r"$\lambda$ (contrainte Sobel)")
    axes[1].set_ylabel("Taux de faux contours Canny (%)")
    axes[1].set_title("Hallucinations de contours vs $\\lambda$")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "lambda_ablation_val.png", dpi=150)
    plt.close(fig)

    if train_full and not fast_dev_run:
        print(f"\n=== Entraînement complet Variante C (50 époques, lambda={best_lambda}) ===", flush=True)
        train_diffusion(
            config_path=config_path,
            variant="C",
            fast_dev_run=False,
            seed_override=seed,
            cache_dir_override=cache_dir,
            lambda_edge_override=best_lambda,
            run_name_override=f"variant_C_seed_{seed}",
        )

    return best_lambda


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-ablation de lambda (Variante C) sur validation.")
    parser.add_argument("--config", default="configs/train_diffusion.yaml")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/phase3")
    parser.add_argument("--train-full", action="store_true", help="Lance aussi les 50 époques avec le meilleur lambda.")
    parser.add_argument("--fast-dev-run", action="store_true")
    args = parser.parse_args()
    run_lambda_ablation(
        config_path=args.config,
        cache_dir_override=args.cache_dir,
        output_dir=args.output_dir,
        train_full=args.train_full,
        fast_dev_run=args.fast_dev_run,
    )


if __name__ == "__main__":
    main()

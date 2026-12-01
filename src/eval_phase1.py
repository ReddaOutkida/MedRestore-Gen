"""Évaluation Phase 1 sur validation : réglage NLM, masque corps, stats par patient et par coupe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.classical_filter import denoise_nlm, tune_nlm_h_factor
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask
from src.models.unet import SharedUNet


def evaluate_phase1(
    config_path: str | Path,
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path = "outputs/phase1",
    cache_dir_override: str | None = None,
    history_path_override: str | Path | None = None,
) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = cache_dir_override if cache_dir_override is not None else cfg["data"]["cache_dir"]
    val_dir = Path(cache_dir) / "val"
    npz_files = sorted(val_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Aucun fichier .npz dans {val_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        m_cfg = cfg["model"]
        model = SharedUNet(
            in_channels=int(m_cfg["in_channels"]),
            out_channels=int(m_cfg["out_channels"]),
            base_channels=int(m_cfg["base_channels"]),
            channel_mults=tuple(m_cfg["channel_mults"]),
            num_res_blocks=int(m_cfg["num_res_blocks"]),
            dropout=float(m_cfg["dropout"]),
            use_time_emb=True,
        ).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

    # 1) Réglage de h_factor du filtre NLM sur validation (par niveau de dose)
    doses = list(cfg["data"]["dose_levels"])
    val_pairs_by_dose: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {d: [] for d in doses}
    for path in npz_files:
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            for dose in doses:
                noisy_vol = data[f"noisy_{dose}"].astype(np.float32)
                for idx in range(clean_vol.shape[0]):
                    val_pairs_by_dose[dose].append((noisy_vol[idx], clean_vol[idx]))

    best_h, tuning_logs = tune_nlm_h_factor(val_pairs_by_dose)
    pd.DataFrame(tuning_logs).to_csv(out_dir / "nlm_tuning_val.csv", index=False)
    with open(out_dir / "best_nlm_params.json", "w", encoding="utf-8") as f:
        json.dump(best_h, f, indent=2)
    print("\n=== Réglage NLM sur validation (h_factor optimal par dose) ===")
    print(best_h)

    # 2) Évaluation complète (image entière + masque corps)
    records: list[dict] = []
    example_slices: dict[str, dict[str, np.ndarray]] = {}
    example_mask: np.ndarray | None = None

    for path in npz_files:
        pid = path.stem
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            for dose in doses:
                noisy_vol = data[f"noisy_{dose}"].astype(np.float32)
                h_opt = best_h[dose]
                for idx in range(clean_vol.shape[0]):
                    clean = clean_vol[idx]
                    noisy = noisy_vol[idx]
                    mask = compute_body_mask(clean)

                    m_noisy = compute_metrics_with_body_mask(noisy, clean, body_mask=mask)
                    records.append({"patient": pid, "slice_idx": idx, "dose": dose, "method": "Bruité", **m_noisy})

                    nlm = denoise_nlm(noisy, h_factor=h_opt)
                    m_nlm = compute_metrics_with_body_mask(nlm, clean, body_mask=mask)
                    records.append({"patient": pid, "slice_idx": idx, "dose": dose, "method": f"NLM (h={h_opt})", **m_nlm})

                    unet_out = None
                    if model is not None:
                        with torch.no_grad():
                            inp = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
                            unet_out = torch.clamp(model(inp), 0.0, 1.0).squeeze().cpu().numpy()
                        m_unet = compute_metrics_with_body_mask(unet_out, clean, body_mask=mask)
                        records.append({"patient": pid, "slice_idx": idx, "dose": dose, "method": "U-Net L1", **m_unet})

                    if pid == npz_files[0].stem and idx == clean_vol.shape[0] // 2:
                        example_mask = mask
                        example_slices[dose] = {
                            "noisy": noisy,
                            "nlm": nlm,
                            "nlm_label": f"NLM (h={h_opt})",
                            "clean": clean,
                        }
                        if unet_out is not None:
                            example_slices[dose]["unet_l1"] = unet_out

    df = pd.DataFrame(records)
    metric_cols = ["psnr_full", "ssim_full", "psnr_body", "ssim_body"]

    # Agrégation par coupe (n_slices)
    summary_slice = df.groupby(["dose", "method"], sort=False)[metric_cols].agg(["mean", "std"]).round(4)
    summary_slice.to_csv(out_dir / "val_metrics_phase1_by_slice.csv")

    # Agrégation par patient (moyenne par patient d'abord, puis mean +- std sur n=3 patients)
    df_patient = df.groupby(["dose", "method", "patient"], sort=False)[metric_cols].mean().reset_index()
    summary_patient = df_patient.groupby(["dose", "method"], sort=False)[metric_cols].agg(["mean", "std"]).round(4)
    summary_patient.to_csv(out_dir / "val_metrics_phase1_by_patient.csv")

    n_patients = df["patient"].nunique()
    n_slices = len(df[df["method"] == "Bruité"]) // max(len(doses), 1)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(f"\n=== Résultats Validation PAR PATIENT (n={n_patients} patients, data_range=1.0) ===")
    print(summary_patient)
    print(f"\n=== Résultats Validation PAR COUPE (n={n_slices} coupes/dose, data_range=1.0) ===")
    print(summary_slice)

    # Figure comparative à 2 doses
    if example_slices:
        cols = 4 if "unet_l1" in example_slices[doses[0]] else 3
        fig, axes = plt.subplots(len(doses), cols, figsize=(4 * cols, 4 * len(doses)))
        if len(doses) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, dose in enumerate(doses):
            items = [
                (f"Bruité ({dose})", example_slices[dose]["noisy"]),
                (str(example_slices[dose]["nlm_label"]), example_slices[dose]["nlm"]),
            ]
            if cols == 4:
                items.append(("U-Net L1", example_slices[dose]["unet_l1"]))
            items.append(("Propre (FBP sans bruit)", example_slices[dose]["clean"]))
            for c, (title, img) in enumerate(items):
                axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                axes[r, c].set_title(title)
                axes[r, c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase1_comparison_2doses.png", dpi=150)
        plt.close(fig)

    if example_mask is not None and doses:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(example_slices[doses[0]]["clean"], cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].set_title("Coupe propre FBP")
        axes[0].axis("off")
        axes[1].imshow(example_mask, cmap="gray")
        axes[1].set_title("Masque du corps (tissus + poumons)")
        axes[1].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "body_mask_example.png", dpi=150)
        plt.close(fig)

    hist_path = Path(history_path_override) if history_path_override else (
        Path(checkpoint_path).parent / "history.json" if checkpoint_path else None
    )
    if hist_path is not None and hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        if hist:
            ep = [h["epoch"] for h in hist]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(ep, [h["train_l1"] for h in hist], label="Train L1")
            ax.plot(ep, [h["val_l1"] for h in hist], label="Val L1")
            ax.set_xlabel("Époque")
            ax.set_ylabel("Perte L1")
            ax.set_title("Courbe d'apprentissage U-Net L1")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            fig.savefig(out_dir / "unet_l1_loss_curve.png", dpi=150)
            plt.close(fig)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation Phase 1 sur validation.")
    parser.add_argument("--config", default="configs/train_unet_l1.yaml")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/unet_l1/seed_42/best.pt")
    parser.add_argument("--history", default=None)
    parser.add_argument("--output-dir", default="outputs/phase1")
    args = parser.parse_args()
    evaluate_phase1(
        args.config,
        args.checkpoint,
        args.output_dir,
        cache_dir_override=args.cache_dir,
        history_path_override=args.history,
    )


if __name__ == "__main__":
    main()

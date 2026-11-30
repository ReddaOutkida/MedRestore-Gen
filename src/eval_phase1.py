"""Évaluation Phase 1 sur validation : Bruité vs NLM vs U-Net L1, tableau et figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.classical_filter import denoise_nlm
from src.metrics.image_metrics import compute_psnr_ssim
from src.models.unet import SharedUNet


def evaluate_phase1(
    config_path: str | Path,
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path = "outputs/phase1",
    cache_dir_override: str | None = None,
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

    records: list[dict] = []
    example_slices: dict[str, dict[str, np.ndarray]] = {}

    for path in npz_files:
        pid = path.stem
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            for dose in cfg["data"]["dose_levels"]:
                noisy_vol = data[f"noisy_{dose}"].astype(np.float32)
                for idx in range(clean_vol.shape[0]):
                    clean = clean_vol[idx]
                    noisy = noisy_vol[idx]

                    p_n, s_n = compute_psnr_ssim(noisy, clean)
                    records.append({"patient": pid, "dose": dose, "method": "Bruité", "psnr": p_n, "ssim": s_n})

                    nlm = denoise_nlm(noisy)
                    p_nlm, s_nlm = compute_psnr_ssim(nlm, clean)
                    records.append({"patient": pid, "dose": dose, "method": "NLM", "psnr": p_nlm, "ssim": s_nlm})

                    unet_out = None
                    if model is not None:
                        with torch.no_grad():
                            inp = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
                            unet_out = torch.clamp(model(inp), 0.0, 1.0).squeeze().cpu().numpy()
                        p_u, s_u = compute_psnr_ssim(unet_out, clean)
                        records.append({"patient": pid, "dose": dose, "method": "U-Net L1", "psnr": p_u, "ssim": s_u})

                    # Sauvegarde une coupe centrale du premier patient de validation pour la figure
                    if pid == npz_files[0].stem and idx == clean_vol.shape[0] // 2:
                        example_slices[dose] = {
                            "noisy": noisy,
                            "nlm": nlm,
                            "clean": clean,
                        }
                        if unet_out is not None:
                            example_slices[dose]["unet_l1"] = unet_out

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["dose", "method"], sort=False)[["psnr", "ssim"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(out_dir / "val_metrics_phase1.csv")
    print("\n=== Résultats Validation Phase 1 ===")
    print(summary)

    # Figure comparative à 2 doses
    doses = list(example_slices.keys())
    if doses:
        cols = 4 if "unet_l1" in example_slices[doses[0]] else 3
        fig, axes = plt.subplots(len(doses), cols, figsize=(4 * cols, 4 * len(doses)))
        if len(doses) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, dose in enumerate(doses):
            items = [
                ("Bruité (" + dose + ")", example_slices[dose]["noisy"]),
                ("NLM", example_slices[dose]["nlm"]),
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

    if checkpoint_path is not None:
        hist_path = Path(checkpoint_path).parent / "history.json"
        if hist_path.exists():
            import json
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            if hist:
                ep = [h["epoch"] for h in hist]
                tr_l1 = [h["train_l1"] for h in hist]
                va_l1 = [h["val_l1"] for h in hist]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(ep, tr_l1, label="Train L1")
                ax.plot(ep, va_l1, label="Val L1")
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
    parser.add_argument("--output-dir", default="outputs/phase1")
    args = parser.parse_args()
    evaluate_phase1(
        args.config,
        args.checkpoint,
        args.output_dir,
        cache_dir_override=args.cache_dir,
    )


if __name__ == "__main__":
    main()

"""Évaluation Phase 2 sur validation : étude DDIM et comparaison A, B, U-Net L1 et NLM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.classical_filter import denoise_nlm
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask
from src.models.diffusion import ConditionalDiffusion
from src.models.unet import SharedUNet


def _load_diffusion_from_ckpt(
    ckpt_path: Path,
    cfg: dict,
    variant: str,
    device: torch.device,
) -> ConditionalDiffusion:
    m_cfg = cfg["model"]
    diff_cfg = cfg["diffusion"]
    unet = SharedUNet(
        in_channels=int(m_cfg["in_channels"]),
        out_channels=int(m_cfg["out_channels"]),
        base_channels=int(m_cfg["base_channels"]),
        channel_mults=tuple(m_cfg["channel_mults"]),
        num_res_blocks=int(m_cfg["num_res_blocks"]),
        dropout=float(m_cfg["dropout"]),
        use_time_emb=True,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_key = "ema_state" if "ema_state" in ckpt else "model_state"
    unet.load_state_dict(ckpt[state_key])
    unet.eval()
    return ConditionalDiffusion(
        unet=unet,
        variant=variant,
        timesteps=int(diff_cfg["timesteps"]),
        schedule=str(diff_cfg["schedule"]),
    ).to(device)


def _load_l1_from_ckpt(ckpt_path: Path, cfg: dict, device: torch.device) -> SharedUNet:
    m_cfg = cfg["model"]
    unet = SharedUNet(
        in_channels=1,
        out_channels=1,
        base_channels=int(m_cfg["base_channels"]),
        channel_mults=tuple(m_cfg["channel_mults"]),
        num_res_blocks=int(m_cfg["num_res_blocks"]),
        dropout=float(m_cfg["dropout"]),
        use_time_emb=True,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    unet.load_state_dict(ckpt["model_state"])
    unet.eval()
    return unet


@torch.no_grad()
def _measure_single_slice_latency(
    fn,
    sample_tensor: torch.Tensor,
    device: torch.device,
    repeats: int = 3,
) -> float:
    """Mesure le temps d'inférence moyen par coupe (en secondes, batch_size=1, AMP)."""
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        _ = fn(sample_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = fn(sample_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times))


@torch.no_grad()
def _run_ddim_on_volume(
    diffusion: ConditionalDiffusion,
    noisy_vol: np.ndarray,
    num_steps: int,
    device: torch.device,
    batch_size: int = 24,
    seed: int = 42,
) -> np.ndarray:
    preds: list[np.ndarray] = []
    gen = torch.Generator(device=device).manual_seed(seed)
    for start in range(0, noisy_vol.shape[0], batch_size):
        batch = torch.from_numpy(noisy_vol[start : start + batch_size]).unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = diffusion.ddim_sample(batch, num_steps=num_steps, eta=0.0, generator=gen)
        preds.append(out.float().squeeze(1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def evaluate_phase2(
    config_path: str | Path,
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    ckpt_l1: str | Path | None = None,
    cache_dir_override: str | None = None,
    output_dir: str | Path = "outputs/phase2",
    nlm_h_factor: float = 2.0,
    skip_ablation: bool = False,
    ddim_steps_override: int | None = None,
) -> None:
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
    diff_a = _load_diffusion_from_ckpt(Path(ckpt_a), cfg, "A", device)
    diff_b = _load_diffusion_from_ckpt(Path(ckpt_b), cfg, "B", device)
    model_l1 = _load_l1_from_ckpt(Path(ckpt_l1), cfg, device) if ckpt_l1 and Path(ckpt_l1).exists() else None

    doses = list(cfg["data"]["dose_levels"])
    ddim_steps_list = [int(s) for s in cfg["diffusion"]["ddim_steps_study"]]
    seed = int(cfg["seed"])

    # Charger la validation en mémoire
    val_data: list[tuple[str, np.ndarray, dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in npz_files:
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            noisy_map = {d: data[f"noisy_{d}"].astype(np.float32) for d in doses}
            masks = [compute_body_mask(clean_vol[i]) for i in range(clean_vol.shape[0])]
            val_data.append((path.stem, clean_vol, noisy_map, masks))

    sample_1 = torch.from_numpy(val_data[0][2][doses[0]][:1]).unsqueeze(1).to(device)

    # 1) Étude DDIM : qualité vs nombre de pas vs temps d'inférence
    if not skip_ablation:
        ddim_records: list[dict] = []
        ablation_indices_by_pid: dict[str, np.ndarray] = {}
        for pid, clean_vol, _, _ in val_data:
            n_sl = clean_vol.shape[0]
            k = min(10, n_sl)
            ablation_indices_by_pid[pid] = np.linspace(0, n_sl - 1, k, dtype=int)

        for variant, diff_model in [("A", diff_a), ("B", diff_b)]:
            for steps in ddim_steps_list:
                t_start = time.perf_counter()
                gen_lat = torch.Generator(device=device).manual_seed(seed)
                latency_s = _measure_single_slice_latency(
                    lambda x: diff_model.ddim_sample(x, num_steps=steps, eta=0.0, generator=gen_lat),
                    sample_1,
                    device=device,
                    repeats=3,
                )
                for pid, clean_vol, noisy_map, masks in val_data:
                    sub_idx = ablation_indices_by_pid[pid]
                    for dose in doses:
                        pred_sub = _run_ddim_on_volume(
                            diff_model, noisy_map[dose][sub_idx], num_steps=steps, device=device, seed=seed
                        )
                        for local_i, orig_idx in enumerate(sub_idx):
                            m = compute_metrics_with_body_mask(
                                pred_sub[local_i], clean_vol[orig_idx], body_mask=masks[orig_idx]
                            )
                            ddim_records.append(
                                {
                                    "variant": f"DDPM {variant}",
                                    "ddim_steps": steps,
                                    "latency_s_per_slice": round(latency_s, 4),
                                    "patient": pid,
                                    "slice_idx": int(orig_idx),
                                    "dose": dose,
                                    **m,
                                }
                            )
                print(
                    f"[Étude DDIM] Variante {variant} | {steps} pas terminé en "
                    f"{time.perf_counter() - t_start:.1f}s (latence={latency_s:.3f}s/coupe)",
                    flush=True,
                )

        df_ddim = pd.DataFrame(ddim_records)
        ddim_summary = (
            df_ddim.groupby(["variant", "ddim_steps", "dose"], sort=False)[
                ["psnr_full", "ssim_full", "psnr_body", "ssim_body", "latency_s_per_slice"]
            ]
            .mean()
            .round(4)
        )
        ddim_summary.to_csv(out_dir / "ddim_ablation_val.csv")

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 220)
        print("\n=== Étude DDIM sur validation (qualité vs pas vs temps/coupe) ===")
        print(ddim_summary)

        best_steps_by_var: dict[str, int] = {}
        for var_label in ["DDPM A", "DDPM B"]:
            sub = df_ddim[df_ddim["variant"] == var_label].groupby("ddim_steps")["psnr_body"].mean()
            best_steps_by_var[var_label] = int(sub.idxmax())
        print("\nMeilleurs pas DDIM sur validation (PSNR_body moyen) :", best_steps_by_var)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for var_label, marker in [("DDPM A", "o-"), ("DDPM B", "s-")]:
            for dose in doses:
                sub = (
                    df_ddim[(df_ddim["variant"] == var_label) & (df_ddim["dose"] == dose)]
                    .groupby("ddim_steps")[["psnr_body", "ssim_body", "latency_s_per_slice"]]
                    .mean()
                    .reset_index()
                )
                lbl = f"{var_label} ({dose})"
                axes[0].plot(sub["ddim_steps"], sub["psnr_body"], marker, label=lbl)
                axes[1].plot(sub["latency_s_per_slice"], sub["ssim_body"], marker, label=lbl)
        axes[0].set_xlabel("Nombre de pas DDIM")
        axes[0].set_ylabel("PSNR masque corps (dB)")
        axes[0].set_title("Qualité vs nombre de pas DDIM")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel("Temps d'inférence par coupe (s)")
        axes[1].set_ylabel("SSIM masque corps")
        axes[1].set_title("Compromis SSIM / temps d'inférence")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(out_dir / "ddim_tradeoff_curve.png", dpi=150)
        plt.close(fig)
    else:
        chosen = int(ddim_steps_override or cfg["diffusion"].get("ddim_steps_val", 50))
        best_steps_by_var = {"DDPM A": chosen, "DDPM B": chosen}
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 220)
        print(f"\n[Skip Ablation] Comparaison complète à {chosen} pas DDIM.", flush=True)

    if ddim_steps_override is not None:
        best_steps_by_var = {"DDPM A": int(ddim_steps_override), "DDPM B": int(ddim_steps_override)}

    # 2) Tableau comparatif complet sur validation : Bruité, NLM, U-Net L1, DDPM A, DDPM B
    comp_records: list[dict] = []
    example_slices: dict[str, dict[str, np.ndarray]] = {}
    first_pid = val_data[0][0]
    mid_idx = val_data[0][1].shape[0] // 2

    best_s_a = best_steps_by_var["DDPM A"]
    best_s_b = best_steps_by_var["DDPM B"]

    for pid, clean_vol, noisy_map, masks in val_data:
        print(f"[Comparaison complète] Évaluation du patient {pid}...", flush=True)
        for dose in doses:
            noisy_vol = noisy_map[dose]
            pred_a = _run_ddim_on_volume(diff_a, noisy_vol, num_steps=best_s_a, device=device, seed=seed)
            pred_b = _run_ddim_on_volume(diff_b, noisy_vol, num_steps=best_s_b, device=device, seed=seed)

            pred_l1 = None
            if model_l1 is not None:
                l1_batches = []
                with torch.no_grad():
                    for start in range(0, noisy_vol.shape[0], 16):
                        b_t = torch.from_numpy(noisy_vol[start : start + 16]).unsqueeze(1).to(device)
                        l1_batches.append(torch.clamp(model_l1(b_t), 0.0, 1.0).squeeze(1).cpu().numpy())
                pred_l1 = np.concatenate(l1_batches, axis=0)

            for idx in range(clean_vol.shape[0]):
                clean = clean_vol[idx]
                noisy = noisy_vol[idx]
                mask = masks[idx]

                comp_records.append(
                    {"patient": pid, "slice_idx": idx, "dose": dose, "method": "Bruité",
                     **compute_metrics_with_body_mask(noisy, clean, body_mask=mask)}
                )
                nlm = denoise_nlm(noisy, h_factor=nlm_h_factor)
                comp_records.append(
                    {"patient": pid, "slice_idx": idx, "dose": dose, "method": f"NLM (h={nlm_h_factor})",
                     **compute_metrics_with_body_mask(nlm, clean, body_mask=mask)}
                )
                if pred_l1 is not None:
                    comp_records.append(
                        {"patient": pid, "slice_idx": idx, "dose": dose, "method": "U-Net L1",
                         **compute_metrics_with_body_mask(pred_l1[idx], clean, body_mask=mask)}
                    )
                comp_records.append(
                    {"patient": pid, "slice_idx": idx, "dose": dose, "method": f"DDPM A (DDIM-{best_s_a})",
                     **compute_metrics_with_body_mask(pred_a[idx], clean, body_mask=mask)}
                )
                comp_records.append(
                    {"patient": pid, "slice_idx": idx, "dose": dose, "method": f"DDPM B (DDIM-{best_s_b})",
                     **compute_metrics_with_body_mask(pred_b[idx], clean, body_mask=mask)}
                )

                if pid == first_pid and idx == mid_idx:
                    example_slices[dose] = {
                        "Bruité": noisy,
                        f"NLM (h={nlm_h_factor})": nlm,
                        f"DDPM A\n(DDIM-{best_s_a})": pred_a[idx],
                        f"DDPM B\n(DDIM-{best_s_b})": pred_b[idx],
                        "Propre (FBP)": clean,
                    }
                    if pred_l1 is not None:
                        example_slices[dose]["U-Net L1"] = pred_l1[idx]

    df_comp = pd.DataFrame(comp_records)
    metric_cols = ["psnr_full", "ssim_full", "psnr_body", "ssim_body"]
    by_slice = df_comp.groupby(["dose", "method"], sort=False)[metric_cols].agg(["mean", "std"]).round(4)
    by_patient_df = df_comp.groupby(["dose", "method", "patient"], sort=False)[metric_cols].mean().reset_index()
    by_patient = by_patient_df.groupby(["dose", "method"], sort=False)[metric_cols].agg(["mean", "std"]).round(4)

    by_slice.to_csv(out_dir / "val_metrics_phase2_by_slice.csv")
    by_patient.to_csv(out_dir / "val_metrics_phase2_by_patient.csv")

    print(f"\n=== Comparaison Phase 2 PAR PATIENT (n={df_comp['patient'].nunique()} patients) ===")
    print(by_patient)
    print(f"\n=== Comparaison Phase 2 PAR COUPE ===")
    print(by_slice)

    # 3) Point de contrôle : règle de repli
    mean_noisy_body = float(df_comp[df_comp["method"] == "Bruité"]["psnr_body"].mean())
    mean_a_body = float(df_comp[df_comp["method"] == f"DDPM A (DDIM-{best_s_a})"]["psnr_body"].mean())
    a_ok = np.isfinite(mean_a_body) and (mean_a_body > mean_noisy_body)
    print(
        f"\n=== Point de contrôle Phase 2 (Règle de repli) ===\n"
        f"DDPM A PSNR_body moyen = {mean_a_body:.2f} dB vs Bruité = {mean_noisy_body:.2f} dB -> "
        f"{'EXPLOITABLE (pas de repli nécessaire)' if a_ok else 'ALERTE : envisager repli à 64 px'}"
    )

    # 4) Figure comparative visuelle
    if example_slices:
        ordered_keys = ["Bruité", f"NLM (h={nlm_h_factor})"]
        if model_l1 is not None:
            ordered_keys.append("U-Net L1")
        ordered_keys.extend([f"DDPM A\n(DDIM-{best_s_a})", f"DDPM B\n(DDIM-{best_s_b})", "Propre (FBP)"])
        cols = len(ordered_keys)
        fig, axes = plt.subplots(len(doses), cols, figsize=(3.4 * cols, 3.6 * len(doses)))
        if len(doses) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, dose in enumerate(doses):
            for c, k in enumerate(ordered_keys):
                axes[r, c].imshow(example_slices[dose][k], cmap="gray", vmin=0.0, vmax=1.0)
                title = f"{k} ({dose})" if c == 0 else k
                axes[r, c].set_title(title, fontsize=9)
                axes[r, c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase2_comparison_2doses.png", dpi=150)
        plt.close(fig)

    # 5) Courbes d'apprentissage A et B (history.json ou champ 'history' du checkpoint)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    plotted = False
    for label, ckpt in [("DDPM A", Path(ckpt_a)), ("DDPM B", Path(ckpt_b))]:
        hist = None
        hist_file = ckpt.parent / "history.json"
        if hist_file.exists():
            with open(hist_file, "r", encoding="utf-8") as f:
                hist = json.load(f)
        elif ckpt.exists():
            loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
            hist = loaded.get("history")
        if hist:
            ep = [h["epoch"] for h in hist]
            ax.plot(ep, [h["train_mse"] for h in hist], label=f"{label} Train MSE")
            ax.plot(ep, [h["val_mse"] for h in hist], "--", label=f"{label} Val MSE")
            plotted = True
    if plotted:
        ax.set_xlabel("Époque")
        ax.set_ylabel("Perte MSE (bruit)")
        ax.set_title("Courbes d'apprentissage Diffusion A vs B")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / "phase2_loss_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation Phase 2 sur validation (DDIM + A/B/L1/NLM).")
    parser.add_argument("--config", default="configs/train_diffusion.yaml")
    parser.add_argument("--ckpt-a", required=True)
    parser.add_argument("--ckpt-b", required=True)
    parser.add_argument("--ckpt-l1", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/phase2")
    parser.add_argument("--nlm-h", type=float, default=2.0)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--ddim-steps", type=int, default=None)
    args = parser.parse_args()
    evaluate_phase2(
        config_path=args.config,
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        ckpt_l1=args.ckpt_l1,
        cache_dir_override=args.cache_dir,
        output_dir=args.output_dir,
        nlm_h_factor=args.nlm_h,
        skip_ablation=args.skip_ablation,
        ddim_steps_override=args.ddim_steps,
    )


if __name__ == "__main__":
    main()

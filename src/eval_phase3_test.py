"""Évaluation finale Phase 3 sur le jeu de test indépendant (5 patients, 2 doses)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import torch
import yaml

from src.baselines.classical_filter import denoise_nlm
from src.eval_phase2 import (
    _load_diffusion_from_ckpt,
    _load_l1_from_ckpt,
    _measure_single_slice_latency,
    _run_ddim_on_volume,
)
from src.metrics.contour_metrics import (
    calibrate_canny_on_val,
    compute_contour_metrics,
    extract_canny_edges,
    patient_bootstrap_ci,
)
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask


@torch.no_grad()
def _compute_variance_maps_subset(
    diffusion,
    noisy_slices: np.ndarray,
    num_draws: int,
    ddim_steps: int,
    eta: float,
    device: torch.device,
    base_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Génère num_draws tirages stochastiques DDIM et retourne (mean_map, std_map)."""
    draws = []
    batch_t = torch.from_numpy(noisy_slices).unsqueeze(1).to(device)
    for d in range(num_draws):
        gen = torch.Generator(device=device).manual_seed(base_seed + 100 * d)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = diffusion.ddim_sample(batch_t, num_steps=ddim_steps, eta=eta, generator=gen)
        draws.append(out.float().squeeze(1).cpu().numpy())
    stack = np.stack(draws, axis=0)  # (K, N, H, W)
    return np.mean(stack, axis=0), np.std(stack, axis=0)


def _format_ci(mean_v: float, low_v: float, high_v: float, fmt: str = "{:.2f}") -> str:
    return f"{fmt.format(mean_v)} [{fmt.format(low_v)}, {fmt.format(high_v)}]"


def evaluate_phase3_test(
    config_path: str | Path,
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    ckpt_c: str | Path,
    ckpt_l1: str | Path,
    cache_dir_override: str | None = None,
    canny_json: str | Path | None = None,
    output_dir: str | Path = "outputs/phase3",
    nlm_h_factor: float = 2.0,
    ddim_steps: int = 50,
    variance_draws: int = 8,
    variance_slices_per_patient: int = 4,
    variance_ddim_steps: int = 25,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir_override if cache_dir_override is not None else cfg["data"]["cache_dir"]
    doses = list(cfg["data"]["dose_levels"])
    seed = int(cfg["seed"])

    # 1) Charger ou calibrer les seuils Canny STRICTEMENT sur validation (jamais sur test)
    if canny_json is not None and Path(canny_json).exists():
        with open(canny_json, "r", encoding="utf-8") as f:
            canny_params = json.load(f)
    else:
        val_dir = Path(cache_dir) / "val"
        val_files = sorted(val_dir.glob("*.npz"))
        if not val_files:
            raise FileNotFoundError(f"Validation introuvable pour calibrer Canny : {val_dir}")
        clean_val, masks_val = [], []
        for vf in val_files:
            with np.load(vf) as d:
                cv = d["clean"].astype(np.float32)
                idx = np.linspace(0, cv.shape[0] - 1, min(10, cv.shape[0]), dtype=int)
                for i in idx:
                    clean_val.append(cv[i])
                    masks_val.append(compute_body_mask(cv[i]))
        canny_params = calibrate_canny_on_val(clean_val, masks_val)
        with open(out_dir / "canny_params_val.json", "w", encoding="utf-8") as f:
            json.dump(canny_params, f, indent=2)
    print("Paramètres Canny (fixés sur validation) :", canny_params, flush=True)

    # 2) Charger les 5 patients de test
    test_dir = Path(cache_dir) / "test"
    test_files = sorted(test_dir.glob("*.npz"))
    if not test_files:
        raise FileNotFoundError(f"Aucun fichier .npz dans {test_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_l1 = _load_l1_from_ckpt(Path(ckpt_l1), cfg, device)
    diff_a = _load_diffusion_from_ckpt(Path(ckpt_a), cfg, "A", device)
    diff_b = _load_diffusion_from_ckpt(Path(ckpt_b), cfg, "B", device)
    diff_c = _load_diffusion_from_ckpt(Path(ckpt_c), cfg, "C", device)

    test_data: list[tuple[str, np.ndarray, dict[str, np.ndarray], list[np.ndarray]]] = []
    for path in test_files:
        with np.load(path) as data:
            clean_vol = data["clean"].astype(np.float32)
            noisy_map = {d: data[f"noisy_{d}"].astype(np.float32) for d in doses}
            masks = [compute_body_mask(clean_vol[i]) for i in range(clean_vol.shape[0])]
            test_data.append((path.stem, clean_vol, noisy_map, masks))

    # 3) Latence d'inférence par coupe (batch_size=1)
    sample_1 = torch.from_numpy(test_data[0][2][doses[0]][:1]).unsqueeze(1).to(device)
    t_nlm0 = time.perf_counter()
    _ = denoise_nlm(test_data[0][2][doses[0]][0], h_factor=nlm_h_factor)
    lat_nlm = time.perf_counter() - t_nlm0
    lat_l1 = _measure_single_slice_latency(lambda x: model_l1(x), sample_1, device, repeats=5)
    lat_diff = _measure_single_slice_latency(
        lambda x: diff_c.ddim_sample(x, num_steps=ddim_steps, eta=0.0, generator=torch.Generator(device=device).manual_seed(seed)),
        sample_1,
        device,
        repeats=3,
    )
    latency_map = {
        "Bruité": 0.0,
        f"NLM (h={nlm_h_factor})": round(lat_nlm, 4),
        "U-Net L1": round(lat_l1, 4),
        f"DDPM A (DDIM-{ddim_steps})": round(lat_diff, 4),
        f"DDPM B (DDIM-{ddim_steps})": round(lat_diff, 4),
        f"DDPM C (DDIM-{ddim_steps})": round(lat_diff, 4),
    }

    # 4) Évaluation complète sur les 5 patients de test
    records: list[dict] = []
    # Stocker exemples pour figures (1er patient coupe centrale + suivi meilleur/pire cas pour C)
    vis_examples: dict[str, dict[str, np.ndarray]] = {}
    c_slice_scores: list[tuple[float, str, str, int, dict[str, np.ndarray]]] = []

    for p_idx, (pid, clean_vol, noisy_map, masks) in enumerate(test_data):
        print(f"[Test Phase 3] Évaluation patient {pid} ({p_idx + 1}/{len(test_data)})...", flush=True)
        for dose in doses:
            noisy_vol = noisy_map[dose]

            l1_batches = []
            with torch.no_grad():
                for start in range(0, noisy_vol.shape[0], 24):
                    b_t = torch.from_numpy(noisy_vol[start : start + 24]).unsqueeze(1).to(device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        l1_batches.append(torch.clamp(model_l1(b_t), 0.0, 1.0).float().squeeze(1).cpu().numpy())
            pred_l1 = np.concatenate(l1_batches, axis=0)

            pred_a = _run_ddim_on_volume(diff_a, noisy_vol, num_steps=ddim_steps, device=device, seed=seed)
            pred_b = _run_ddim_on_volume(diff_b, noisy_vol, num_steps=ddim_steps, device=device, seed=seed)
            pred_c = _run_ddim_on_volume(diff_c, noisy_vol, num_steps=ddim_steps, device=device, seed=seed)

            for idx in range(clean_vol.shape[0]):
                clean = clean_vol[idx]
                noisy = noisy_vol[idx]
                mask = masks[idx]
                nlm = denoise_nlm(noisy, h_factor=nlm_h_factor)

                method_outputs = {
                    "Bruité": noisy,
                    f"NLM (h={nlm_h_factor})": nlm,
                    "U-Net L1": pred_l1[idx],
                    f"DDPM A (DDIM-{ddim_steps})": pred_a[idx],
                    f"DDPM B (DDIM-{ddim_steps})": pred_b[idx],
                    f"DDPM C (DDIM-{ddim_steps})": pred_c[idx],
                }
                for m_name, pred_img in method_outputs.items():
                    m_img = compute_metrics_with_body_mask(pred_img, clean, body_mask=mask)
                    m_cnt = compute_contour_metrics(
                        pred_img,
                        clean,
                        body_mask=mask,
                        sigma=canny_params["sigma"],
                        low_threshold=canny_params["low_threshold"],
                        high_threshold=canny_params["high_threshold"],
                        tolerance_d=canny_params["tolerance_d"],
                    )
                    records.append(
                        {
                            "patient": pid,
                            "slice_idx": idx,
                            "dose": dose,
                            "method": m_name,
                            "latency_s_per_slice": latency_map[m_name],
                            **m_img,
                            **m_cnt,
                        }
                    )
                    if m_name.startswith("DDPM C"):
                        c_slice_scores.append(
                            (
                                m_img["psnr_body"],
                                pid,
                                dose,
                                idx,
                                {
                                    "noisy": noisy,
                                    "nlm": nlm,
                                    "l1": pred_l1[idx],
                                    "a": pred_a[idx],
                                    "b": pred_b[idx],
                                    "c": pred_c[idx],
                                    "clean": clean,
                                    "mask": mask,
                                },
                            )
                        )

                if p_idx == 0 and idx == clean_vol.shape[0] // 2:
                    vis_examples[dose] = {
                        "Bruité": noisy,
                        f"NLM (h={nlm_h_factor})": nlm,
                        "U-Net L1": pred_l1[idx],
                        f"DDPM A\n(DDIM-{ddim_steps})": pred_a[idx],
                        f"DDPM B\n(DDIM-{ddim_steps})": pred_b[idx],
                        f"DDPM C\n(DDIM-{ddim_steps})": pred_c[idx],
                        "Propre (FBP)": clean,
                        "mask": mask,
                    }

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "test_metrics_phase3_all_slices.csv", index=False)

    # Agrégation par patient (n=5) + Bootstrap 95 %
    metric_cols = ["psnr_full", "ssim_full", "psnr_body", "ssim_body", "false_contour_rate", "contour_error_px", "contour_f1"]
    df_pat = df.groupby(["dose", "method", "patient"], sort=False)[metric_cols + ["latency_s_per_slice"]].mean().reset_index()
    df_pat.to_csv(out_dir / "test_metrics_phase3_by_patient_raw.csv", index=False)

    boot_rows = []
    for dose in doses:
        for method in df["method"].unique():
            sub = df_pat[(df_pat["dose"] == dose) & (df_pat["method"] == method)]
            row = {"dose": dose, "method": method, "latency_s": round(float(sub["latency_s_per_slice"].mean()), 4)}
            for col in metric_cols:
                m, lo, hi = patient_bootstrap_ci(sub[col].to_numpy(), n_bootstrap=2000, ci=0.95, seed=seed)
                row[f"{col}_mean"] = round(m, 4)
                row[f"{col}_ci95_low"] = round(lo, 4)
                row[f"{col}_ci95_high"] = round(hi, 4)
            boot_rows.append(row)

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(out_dir / "test_metrics_phase3_bootstrap.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"\n=== Résultats Finaux TEST (n={df['patient'].nunique()} patients, IC 95% bootstrap patient) ===")
    summary_disp = df_boot[["dose", "method", "psnr_body_mean", "psnr_body_ci95_low", "psnr_body_ci95_high",
                            "ssim_body_mean", "false_contour_rate_mean", "false_contour_rate_ci95_low",
                            "false_contour_rate_ci95_high", "contour_error_px_mean", "latency_s"]]
    print(summary_disp.to_string(index=False))

    # 5) Cartes de variance sur K=8 tirages stochastiques (4 coupes/patient = 20 coupes/dose) pour B et C
    print(f"\n[Test Phase 3] Cartes de variance ({variance_draws} tirages, DDIM-{variance_ddim_steps})...", flush=True)
    var_rows = []
    var_vis_bundle: dict[str, np.ndarray] | None = None
    for p_idx, (pid, clean_vol, noisy_map, masks) in enumerate(test_data):
        sel_idx = np.linspace(0, clean_vol.shape[0] - 1, min(variance_slices_per_patient, clean_vol.shape[0]), dtype=int)
        for dose in doses:
            noisy_sub = noisy_map[dose][sel_idx]
            mean_b, std_b = _compute_variance_maps_subset(
                diff_b, noisy_sub, variance_draws, variance_ddim_steps, eta=0.5, device=device, base_seed=seed + p_idx * 1000
            )
            mean_c, std_c = _compute_variance_maps_subset(
                diff_c, noisy_sub, variance_draws, variance_ddim_steps, eta=0.5, device=device, base_seed=seed + p_idx * 1000
            )
            for local_i, orig_i in enumerate(sel_idx):
                m = masks[int(orig_i)]
                var_rows.append({"patient": pid, "dose": dose, "slice_idx": int(orig_i), "method": "DDPM B",
                                 "std_body_mean": float(std_b[local_i][m].mean()),
                                 "var_body_mean": float((std_b[local_i][m] ** 2).mean())})
                var_rows.append({"patient": pid, "dose": dose, "slice_idx": int(orig_i), "method": "DDPM C",
                                 "std_body_mean": float(std_c[local_i][m].mean()),
                                 "var_body_mean": float((std_c[local_i][m] ** 2).mean())})
            if p_idx == 0 and dose == doses[-1]:
                mid_local = len(sel_idx) // 2
                var_vis_bundle = {
                    "noisy": noisy_sub[mid_local],
                    "clean": clean_vol[int(sel_idx[mid_local])],
                    "mean_b": mean_b[mid_local],
                    "std_b": std_b[mid_local],
                    "mean_c": mean_c[mid_local],
                    "std_c": std_c[mid_local],
                }

    df_var = pd.DataFrame(var_rows)
    df_var_summary = df_var.groupby(["dose", "method"])[["std_body_mean", "var_body_mean"]].mean().round(6)
    df_var_summary.to_csv(out_dir / "test_variance_summary.csv")
    print("\n=== Résumé des cartes de variance (8 tirages, masque corps) ===")
    print(df_var_summary)

    # 6) Génération des figures finales
    _save_phase3_figures(
        out_dir=out_dir,
        doses=doses,
        ddim_steps=ddim_steps,
        nlm_h_factor=nlm_h_factor,
        vis_examples=vis_examples,
        var_vis_bundle=var_vis_bundle,
        c_slice_scores=c_slice_scores,
        df_boot=df_boot,
        canny_params=canny_params,
        ckpt_c=Path(ckpt_c),
    )


def _save_phase3_figures(
    out_dir: Path,
    doses: list[str],
    ddim_steps: int,
    nlm_h_factor: float,
    vis_examples: dict[str, dict[str, np.ndarray]],
    var_vis_bundle: dict[str, np.ndarray] | None,
    c_slice_scores: list[tuple[float, str, str, int, dict[str, np.ndarray]]],
    df_boot: pd.DataFrame,
    canny_params: dict,
    ckpt_c: Path,
) -> None:
    # Fig 1 : Comparaison multi-méthodes avec zoom pulmonaire
    if vis_examples:
        keys = [
            "Bruité", f"NLM (h={nlm_h_factor})", "U-Net L1",
            f"DDPM A\n(DDIM-{ddim_steps})", f"DDPM B\n(DDIM-{ddim_steps})",
            f"DDPM C\n(DDIM-{ddim_steps})", "Propre (FBP)",
        ]
        # Ajouter 1 ligne de zoom sur le poumon droit/gauche pour la dose basse
        fig, axes = plt.subplots(len(doses) + 1, len(keys), figsize=(3.1 * len(keys), 3.3 * (len(doses) + 1)))
        for r, dose in enumerate(doses):
            for c, k in enumerate(keys):
                axes[r, c].imshow(vis_examples[dose][k], cmap="gray", vmin=0.0, vmax=1.0)
                axes[r, c].set_title(f"{k} ({dose})" if c == 0 else k, fontsize=9)
                axes[r, c].axis("off")
        low_dose = doses[-1]
        for c, k in enumerate(keys):
            zoom = vis_examples[low_dose][k][75:185, 65:175]
            axes[len(doses), c].imshow(zoom, cmap="gray", vmin=0.0, vmax=1.0)
            axes[len(doses), c].set_title("Zoom (" + low_dose + ")", fontsize=8)
            axes[len(doses), c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase3_test_comparison_zooms.png", dpi=150)
        plt.close(fig)

        # Fig 2 : Cartes d'erreur |pred - clean| (dose basse) + cartes de variance B & C
        err_keys = [f"NLM (h={nlm_h_factor})", "U-Net L1", f"DDPM A\n(DDIM-{ddim_steps})", f"DDPM B\n(DDIM-{ddim_steps})", f"DDPM C\n(DDIM-{ddim_steps})"]
        ncols = len(err_keys) + (2 if var_vis_bundle is not None else 0)
        fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.4))
        clean_low = vis_examples[low_dose]["Propre (FBP)"]
        for c, k in enumerate(err_keys):
            err = np.abs(vis_examples[low_dose][k] - clean_low)
            im = axes[c].imshow(err, cmap="inferno", vmin=0.0, vmax=0.15)
            axes[c].set_title(f"Erreur |{k.splitlines()[0]}|", fontsize=9)
            axes[c].axis("off")
        if var_vis_bundle is not None:
            axes[len(err_keys)].imshow(var_vis_bundle["std_b"], cmap="viridis", vmin=0.0, vmax=0.05)
            axes[len(err_keys)].set_title("Écart-type B (8 tirages)", fontsize=9)
            axes[len(err_keys)].axis("off")
            axes[len(err_keys) + 1].imshow(var_vis_bundle["std_c"], cmap="viridis", vmin=0.0, vmax=0.05)
            axes[len(err_keys) + 1].set_title("Écart-type C (8 tirages)", fontsize=9)
            axes[len(err_keys) + 1].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase3_error_and_variance_maps.png", dpi=150)
        plt.close(fig)

        # Fig 3 : Visualisation Canny (vrais vs faux contours) sur zoom dose basse
        canny_keys = ["U-Net L1", f"DDPM B\n(DDIM-{ddim_steps})", f"DDPM C\n(DDIM-{ddim_steps})"]
        fig, axes = plt.subplots(1, len(canny_keys), figsize=(4.5 * len(canny_keys), 4.5))
        mask_low = vis_examples[low_dose]["mask"]
        e_ref = extract_canny_edges(
            clean_low,
            sigma=canny_params["sigma"],
            low_threshold=canny_params["low_threshold"],
            high_threshold=canny_params["high_threshold"],
            body_mask=mask_low,
        )
        dist_to_ref = distance_transform_edt(~e_ref)
        tol = int(canny_params["tolerance_d"])
        for c, k in enumerate(canny_keys):
            pred_img = vis_examples[low_dose][k]
            e_pred = extract_canny_edges(
                pred_img,
                sigma=canny_params["sigma"],
                low_threshold=canny_params["low_threshold"],
                high_threshold=canny_params["high_threshold"],
                body_mask=mask_low,
            )
            true_c = e_pred & (dist_to_ref <= tol)
            false_c = e_pred & (dist_to_ref > tol)
            rgb = np.stack([pred_img, pred_img, pred_img], axis=-1)
            rgb[true_c] = [0.1, 0.9, 0.2]   # Vert : contours vrais
            rgb[false_c] = [0.95, 0.15, 0.15]  # Rouge : faux contours (hallucinations)
            axes[c].imshow(rgb[70:190, 60:180])
            axes[c].set_title(f"{k.splitlines()[0]}\n(vert=vrai, rouge=faux contour)", fontsize=9)
            axes[c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase3_canny_false_contours.png", dpi=150)
        plt.close(fig)

    # Fig 4 : Cas réussi vs cas d'échec (min vs max PSNR_body pour DDPM C sur test)
    if c_slice_scores:
        c_sorted = sorted(c_slice_scores, key=lambda x: x[0])
        worst = c_sorted[0]
        best = c_sorted[-1]
        fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
        for r, (label, item) in enumerate([("Cas réussi (max PSNR C)", best), ("Cas difficile / échec (min PSNR C)", worst)]):
            score, pid, dose, idx, imgs = item
            panels = [
                (f"{label}\n{pid} ({dose}) Bruité", imgs["noisy"]),
                ("U-Net L1", imgs["l1"]),
                (f"DDPM C ({score:.1f} dB)", imgs["c"]),
                ("Propre (FBP)", imgs["clean"]),
                ("Erreur |C - Propre|", np.abs(imgs["c"] - imgs["clean"])),
            ]
            for c, (t, im) in enumerate(panels):
                cmap = "inferno" if c == 4 else "gray"
                vmax = 0.15 if c == 4 else 1.0
                axes[r, c].imshow(im, cmap=cmap, vmin=0.0, vmax=vmax)
                axes[r, c].set_title(t, fontsize=9)
                axes[r, c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "phase3_success_and_failure_cases.png", dpi=150)
        plt.close(fig)

    # Fig 5 : Graphique comparatif avec IC 95 % par bootstrap patient
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plot_specs = [
        ("psnr_body", "PSNR masque corps (dB)", axes[0]),
        ("ssim_body", "SSIM masque corps", axes[1]),
        ("false_contour_rate", "Taux de faux contours Canny", axes[2]),
    ]
    methods = df_boot["method"].unique().tolist()
    x = np.arange(len(methods))
    width = 0.36
    for col, ylabel, ax in plot_specs:
        for d_i, dose in enumerate(doses):
            sub = df_boot[df_boot["dose"] == dose].set_index("method").loc[methods]
            vals = sub[f"{col}_mean"].to_numpy()
            yerr_low = np.maximum(vals - sub[f"{col}_ci95_low"].to_numpy(), 0.0)
            yerr_high = np.maximum(sub[f"{col}_ci95_high"].to_numpy() - vals, 0.0)
            ax.bar(x + (d_i - 0.5) * width, vals, width=width, yerr=[yerr_low, yerr_high], capsize=3, label=dose)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" (DDIM-", "\n(DDIM-") for m in methods], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_dir / "phase3_bootstrap_ci_plots.png", dpi=150)
    plt.close(fig)

    # Fig 6 : Courbe d'apprentissage Variante C
    hist = None
    hist_file = ckpt_c.parent / "history.json"
    if hist_file.exists():
        with open(hist_file, "r", encoding="utf-8") as f:
            hist = json.load(f)
    elif ckpt_c.exists():
        hist = torch.load(ckpt_c, map_location="cpu", weights_only=False).get("history")
    if hist:
        fig, ax = plt.subplots(figsize=(6, 4))
        ep = [h["epoch"] for h in hist]
        ax.plot(ep, [h["train_loss"] for h in hist], label="Train (MSE + Sobel)")
        ax.plot(ep, [h["val_mse"] for h in hist], "--", label="Val MSE")
        ax.set_xlabel("Époque")
        ax.set_ylabel("Perte")
        ax.set_title("Courbe d'apprentissage Variante C (résiduelle + Sobel)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / "phase3_c_loss_curve.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation finale Phase 3 sur le jeu de test.")
    parser.add_argument("--config", default="configs/train_diffusion.yaml")
    parser.add_argument("--ckpt-a", required=True)
    parser.add_argument("--ckpt-b", required=True)
    parser.add_argument("--ckpt-c", required=True)
    parser.add_argument("--ckpt-l1", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--canny-json", default=None)
    parser.add_argument("--output-dir", default="outputs/phase3")
    parser.add_argument("--nlm-h", type=float, default=2.0)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--variance-draws", type=int, default=8)
    parser.add_argument("--variance-slices", type=int, default=4)
    parser.add_argument("--variance-ddim-steps", type=int, default=25)
    args = parser.parse_args()
    evaluate_phase3_test(
        config_path=args.config,
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        ckpt_c=args.ckpt_c,
        ckpt_l1=args.ckpt_l1,
        cache_dir_override=args.cache_dir,
        canny_json=args.canny_json,
        output_dir=args.output_dir,
        nlm_h_factor=args.nlm_h,
        ddim_steps=args.ddim_steps,
        variance_draws=args.variance_draws,
        variance_slices_per_patient=args.variance_slices,
        variance_ddim_steps=args.variance_ddim_steps,
    )


if __name__ == "__main__":
    main()

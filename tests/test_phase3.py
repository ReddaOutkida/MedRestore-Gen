"""Tests unitaires Phase 3 : perte Sobel (C), métriques Canny, bootstrap et smoke run."""

from pathlib import Path

import numpy as np
import torch
import yaml

from src.ablate_lambda_c import run_lambda_ablation
from src.eval_phase3_test import evaluate_phase3_test
from src.metrics.contour_metrics import calibrate_canny_on_val, compute_contour_metrics, patient_bootstrap_ci
from src.models.diffusion import ConditionalDiffusion, SobelEdgeLoss
from src.models.unet import SharedUNet
from src.train_diffusion import train_diffusion
from src.train_l1 import train as train_l1


def test_sobel_loss_and_variant_c_gradients() -> None:
    sobel = SobelEdgeLoss()
    x = torch.rand(2, 1, 64, 64)
    y = torch.rand(2, 1, 64, 64)
    assert sobel(x, x).item() == 0.0
    assert sobel(x, y).item() > 0.0

    unet = SharedUNet(in_channels=2, out_channels=1, base_channels=8, channel_mults=(1, 2, 4, 4), num_res_blocks=1)
    diff_c = ConditionalDiffusion(unet=unet, variant="C", timesteps=20, schedule="cosine", lambda_edge=0.2)
    loss, x0_hat = diff_c.training_loss(torch.rand(2, 1, 128, 128), torch.rand(2, 1, 128, 128))
    assert torch.isfinite(loss)
    assert x0_hat.shape == (2, 1, 128, 128)
    loss.backward()


def test_variant_c_amp_float16_no_nan() -> None:
    unet = SharedUNet(in_channels=2, out_channels=1, base_channels=8, channel_mults=(1, 2, 4, 4), num_res_blocks=1)
    diff_c = ConditionalDiffusion(unet=unet, variant="C", timesteps=1000, schedule="cosine", lambda_edge=0.5)
    noisy = torch.rand(8, 1, 128, 128)
    clean = torch.rand(8, 1, 128, 128)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        loss, _ = diff_c.training_loss(noisy, clean)
    (loss * 65536.0).backward()
    has_bad = any(
        torch.isnan(p.grad).any().item() or torch.isinf(p.grad).any().item()
        for p in unet.parameters()
        if p.grad is not None
    )
    assert not has_bad


def test_canny_metrics_and_bootstrap() -> None:
    clean = np.zeros((128, 128), dtype=np.float32)
    clean[24:104, 24:104] = 0.7
    mask = np.ones((128, 128), dtype=bool)

    cal = calibrate_canny_on_val([clean], [mask])
    assert "low_threshold" in cal and cal["tolerance_d"] == 2

    m_exact = compute_contour_metrics(clean, clean, body_mask=mask)
    assert m_exact["false_contour_rate"] == 0.0
    assert m_exact["contour_f1"] == 1.0

    # Ajouter une fausse structure (hallucination de contour)
    hallucinated = clean.copy()
    hallucinated[50:75, 50:75] = 0.1
    m_hall = compute_contour_metrics(hallucinated, clean, body_mask=mask)
    assert m_hall["false_contour_rate"] > 0.1
    assert m_hall["contour_error_px"] > 0.0

    mean_v, lo, hi = patient_bootstrap_ci([30.0, 31.0, 32.0, 33.0, 34.0], n_bootstrap=500, seed=42)
    assert lo <= mean_v <= hi


def test_phase3_ablation_and_test_eval_smoke(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(0)
    for split, pids in [("train", ["P1", "P2"]), ("val", ["P3"]), ("test", ["P4", "P5"])]:
        sdir = cache_dir / split
        sdir.mkdir(parents=True)
        for pid in pids:
            base = np.zeros((2, 256, 256), dtype=np.float32)
            base[:, 60:196, 60:196] = 0.6
            np.savez(
                sdir / f"{pid}.npz",
                clean=base,
                noisy_moderate=np.clip(base + rng.normal(0, 0.03, base.shape), 0, 1).astype(np.float32),
                noisy_low=np.clip(base + rng.normal(0, 0.08, base.shape), 0, 1).astype(np.float32),
            )

    cfg_l1 = {
        "experiment_name": "smoke_l1",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 1, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "training": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "amp": False, "num_workers": 0, "checkpoint_every_minutes": 30, "checkpoint_dir": str(tmp_path / "ckpt_l1"), "resume": False},
        "fast_dev_run": {"enabled": True, "num_patients": 2, "epochs": 1},
    }
    cfg_l1_path = tmp_path / "l1.yaml"
    with open(cfg_l1_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_l1, f)
    train_l1(cfg_l1_path, fast_dev_run=True)

    cfg_diff = {
        "experiment_name": "smoke_diff",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 2, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "diffusion": {"timesteps": 20, "schedule": "cosine", "ddim_steps_val": 5, "ddim_steps_study": [5], "ddim_eta": 0.0, "lambda_edge": 0.2, "lambda_ablation_grid": [0.05, 0.2], "ablation_epochs": 1},
        "training": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "ema_decay": 0.99, "amp": False, "num_workers": 0, "eval_sample_every": 1, "checkpoint_every_minutes": 30, "checkpoint_dir": str(tmp_path / "ckpt_diff"), "resume": False},
        "fast_dev_run": {"enabled": True, "num_patients": 2, "epochs": 1},
    }
    cfg_diff_path = tmp_path / "diff.yaml"
    with open(cfg_diff_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_diff, f)

    ckpt_a = train_diffusion(cfg_diff_path, variant="A", fast_dev_run=True)
    ckpt_b = train_diffusion(cfg_diff_path, variant="B", fast_dev_run=True)
    out_p3 = tmp_path / "out_p3"
    best_lam = run_lambda_ablation(cfg_diff_path, output_dir=out_p3, fast_dev_run=True)
    assert best_lam in (0.05, 0.2)
    assert (out_p3 / "lambda_ablation_val.csv").exists()

    ckpt_c = train_diffusion(cfg_diff_path, variant="C", fast_dev_run=True, lambda_edge_override=best_lam)
    evaluate_phase3_test(
        config_path=cfg_diff_path,
        ckpt_a=ckpt_a,
        ckpt_b=ckpt_b,
        ckpt_c=ckpt_c,
        ckpt_l1=tmp_path / "ckpt_l1" / "fast_dev_run" / "best.pt",
        canny_json=out_p3 / "canny_params_val.json",
        output_dir=out_p3,
        ddim_steps=5,
        variance_draws=2,
        variance_slices_per_patient=2,
        variance_ddim_steps=5,
    )
    assert (out_p3 / "test_metrics_phase3_bootstrap.csv").exists()
    assert (out_p3 / "test_variance_summary.csv").exists()
    assert (out_p3 / "phase3_test_comparison_zooms.png").exists()
    assert (out_p3 / "phase3_error_and_variance_maps.png").exists()
    assert (out_p3 / "phase3_canny_false_contours.png").exists()
    assert (out_p3 / "phase3_success_and_failure_cases.png").exists()
    assert (out_p3 / "phase3_bootstrap_ci_plots.png").exists()

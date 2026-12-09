"""Tests unitaires pour la diffusion conditionnelle (A), résiduelle (B) et DDIM."""

from pathlib import Path

import numpy as np
import torch
import yaml

from src.models.diffusion import ConditionalDiffusion, make_beta_schedule
from src.models.unet import SharedUNet
from src.train_diffusion import train_diffusion


def test_beta_schedules_bounds() -> None:
    for sched in ("cosine", "linear"):
        betas = make_beta_schedule(1000, schedule=sched)
        assert betas.shape == (1000,)
        assert torch.all(betas > 0.0) and torch.all(betas < 1.0)


def test_diffusion_a_and_b_loss_and_ddim_shapes() -> None:
    for variant in ("A", "B"):
        unet = SharedUNet(in_channels=2, out_channels=1, base_channels=8, channel_mults=(1, 2, 4, 4), num_res_blocks=1)
        diff = ConditionalDiffusion(unet=unet, variant=variant, timesteps=50, schedule="cosine")

        noisy = torch.rand(2, 1, 128, 128)
        clean = torch.rand(2, 1, 128, 128)
        loss, x0_hat = diff.training_loss(noisy, clean)
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert x0_hat.shape == (2, 1, 128, 128)
        assert x0_hat.min() >= 0.0 and x0_hat.max() <= 1.0
        loss.backward()

        # Échantillonnage DDIM reproductible sur coupe complète 256x256
        full_noisy = torch.rand(1, 1, 256, 256)
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        s1 = diff.ddim_sample(full_noisy, num_steps=5, eta=0.0, generator=g1)
        s2 = diff.ddim_sample(full_noisy, num_steps=5, eta=0.0, generator=g2)
        assert s1.shape == (1, 1, 256, 256)
        assert torch.allclose(s1, s2, atol=1e-6)
        assert s1.min() >= 0.0 and s1.max() <= 1.0


def test_train_diffusion_fast_dev_run_a_and_b(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    for split, pids in [("train", ["P1", "P2"]), ("val", ["P3"])]:
        sdir = cache_dir / split
        sdir.mkdir(parents=True)
        for pid in pids:
            np.savez(
                sdir / f"{pid}.npz",
                clean=np.random.rand(2, 256, 256).astype(np.float32),
                noisy_moderate=np.random.rand(2, 256, 256).astype(np.float32),
                noisy_low=np.random.rand(2, 256, 256).astype(np.float32),
            )

    cfg = {
        "experiment_name": "smoke_diff",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 2, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "diffusion": {"timesteps": 20, "schedule": "cosine", "ddim_steps_val": 5, "ddim_steps_study": [5], "ddim_eta": 0.0},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "ema_decay": 0.99,
            "amp": False,
            "num_workers": 0,
            "eval_sample_every": 1,
            "checkpoint_every_minutes": 30,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "resume": False,
        },
        "fast_dev_run": {"enabled": True, "num_patients": 2, "epochs": 1},
    }
    cfg_path = tmp_path / "diff_cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    for variant in ("A", "B"):
        train_diffusion(cfg_path, variant=variant, fast_dev_run=True)
        assert (tmp_path / "ckpt" / f"fast_dev_run_{variant}" / "best.pt").exists()
        assert (tmp_path / "ckpt" / f"fast_dev_run_{variant}" / "history.json").exists()

    from src.eval_phase2 import evaluate_phase2

    out_dir = tmp_path / "out_p2"
    evaluate_phase2(
        config_path=cfg_path,
        ckpt_a=tmp_path / "ckpt" / "fast_dev_run_A" / "best.pt",
        ckpt_b=tmp_path / "ckpt" / "fast_dev_run_B" / "best.pt",
        output_dir=out_dir,
    )
    assert (out_dir / "ddim_ablation_val.csv").exists()
    assert (out_dir / "val_metrics_phase2_by_patient.csv").exists()
    assert (out_dir / "phase2_comparison_2doses.png").exists()

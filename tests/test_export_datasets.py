"""Tests unitaires pour l'export des datasets original et généré."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.export_datasets import export_datasets
from src.train_diffusion import train_diffusion
from src.train_l1 import train as train_l1


def test_export_datasets_smoke(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    for split, pids in [("train", ["P1"]), ("val", ["P3"]), ("test", ["P2"])]:
        sdir = cache_dir / split
        sdir.mkdir(parents=True)
        for pid in pids:
            base = np.zeros((2, 256, 256), dtype=np.float32)
            base[:, 64:192, 64:192] = 0.7
            np.savez(
                sdir / f"{pid}.npz",
                clean=base,
                noisy_moderate=np.clip(base + rng.normal(0, 0.03, base.shape), 0, 1).astype(np.float32),
                noisy_low=np.clip(base + rng.normal(0, 0.08, base.shape), 0, 1).astype(np.float32),
            )

    cfg_l1 = {
        "experiment_name": "smoke_l1_export",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 1, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "training": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "amp": False, "num_workers": 0, "checkpoint_every_minutes": 30, "checkpoint_dir": str(tmp_path / "ckpt_l1"), "resume": False},
        "fast_dev_run": {"enabled": True, "num_patients": 1, "epochs": 1},
    }
    cfg_l1_path = tmp_path / "l1.yaml"
    with open(cfg_l1_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_l1, f)
    train_l1(cfg_l1_path, fast_dev_run=True)

    cfg_diff = {
        "experiment_name": "smoke_diff_export",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 2, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "diffusion": {"timesteps": 10, "schedule": "cosine", "ddim_steps_val": 4, "ddim_steps_study": [4], "ddim_eta": 0.0, "lambda_edge": 0.2, "lambda_ablation_grid": [0.2], "ablation_epochs": 1},
        "training": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "ema_decay": 0.99, "amp": False, "num_workers": 0, "eval_sample_every": 10, "checkpoint_every_minutes": 30, "checkpoint_dir": str(tmp_path / "ckpt_diff"), "resume": False},
        "fast_dev_run": {"enabled": True, "num_patients": 1, "epochs": 1},
    }
    cfg_diff_path = tmp_path / "diff.yaml"
    with open(cfg_diff_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_diff, f)
    ckpt_b = train_diffusion(cfg_diff_path, variant="B", fast_dev_run=True)

    out_dir = tmp_path / "exported"
    manifest_path = export_datasets(
        config_path=cfg_diff_path,
        cache_dir_override=str(cache_dir),
        output_dir=out_dir,
        original_splits=("train", "test"),
        generated_splits=("test",),
        ckpt_l1=tmp_path / "ckpt_l1" / "fast_dev_run" / "best.pt",
        ckpt_b=ckpt_b,
        include_nlm=True,
        ddim_steps=4,
    )

    assert manifest_path.exists()
    df = pd.read_csv(manifest_path)
    # train has 2 slices x 2 doses = 4 original rows; test has 2 slices x 2 doses x 3 methods = 12 generated rows
    assert len(df) == 16
    assert (out_dir / "dataset_original" / "clean" / "train" / "P1_slice_000.png").exists()
    assert (out_dir / "dataset_generated" / "unet_l1" / "moderate" / "test" / "P2_slice_000.png").exists()
    assert (out_dir / "dataset_generated" / "ddpm_b_ddim4" / "low" / "test" / "P2_slice_001.png").exists()

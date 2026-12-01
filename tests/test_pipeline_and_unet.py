"""Tests unitaires : prétraitement, simulation Radon/Poisson, NLM, métriques et U-Net."""

import numpy as np
import torch

from src.baselines.classical_filter import denoise_nlm, tune_nlm_h_factor
from src.data.dicom_utils import preprocess_slice, select_useful_slices, window_and_normalize_hu
from src.data.noise_sim import simulate_low_dose_pair
from src.metrics.image_metrics import compute_body_mask, compute_metrics_with_body_mask, compute_psnr_ssim
from src.models.unet import SharedUNet


def test_hu_window_and_preprocess() -> None:
    hu = np.array([[-2000.0, -1000.0, 0.0, 1000.0, 3000.0]], dtype=np.float32)
    norm = window_and_normalize_hu(hu, hu_min=-1000.0, hu_max=1000.0)
    assert np.allclose(norm, [[0.0, 0.0, 0.5, 1.0, 1.0]])

    slice_512 = np.full((512, 512), 0.0, dtype=np.float32)
    slice_512[128:384, 128:384] = 200.0
    out = preprocess_slice(slice_512, image_size=256)
    assert out.shape == (256, 256)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_select_useful_slices_bounds() -> None:
    empty = np.full((64, 64), -1000.0, dtype=np.float32)
    tissue = np.full((64, 64), -1000.0, dtype=np.float32)
    tissue[16:48, 16:48] = 50.0
    slices = [empty] * 10 + [tissue] * 50 + [empty] * 10
    selected = select_useful_slices(slices, min_slices=30, max_slices=40)
    assert 30 <= len(selected) <= 40


def test_noise_sim_and_nlm_and_metrics() -> None:
    img = np.zeros((128, 128), dtype=np.float32)
    img[32:96, 32:96] = 0.6
    clean_fbp, noisy_dict = simulate_low_dose_pair(
        img,
        doses_i0={"moderate": 3e4, "low": 5e3},
        num_angles=90,
        mu_scale=0.02,
        rng=np.random.default_rng(0),
    )
    assert clean_fbp.shape == (128, 128)
    assert set(noisy_dict.keys()) == {"moderate", "low"}

    p_mod, _ = compute_psnr_ssim(noisy_dict["moderate"], clean_fbp)
    p_low, _ = compute_psnr_ssim(noisy_dict["low"], clean_fbp)
    assert p_mod > p_low

    nlm_out = denoise_nlm(noisy_dict["low"])
    assert nlm_out.shape == (128, 128)

    mask = compute_body_mask(clean_fbp)
    assert mask.shape == (128, 128) and mask.dtype == bool
    assert 0.1 < mask.mean() < 0.8

    m = compute_metrics_with_body_mask(nlm_out, clean_fbp, body_mask=mask)
    assert set(m.keys()) == {"psnr_full", "ssim_full", "psnr_body", "ssim_body"}

    best_h, logs = tune_nlm_h_factor({"low": [(noisy_dict["low"], clean_fbp)]}, h_grid=(0.8, 1.5))
    assert best_h["low"] in (0.8, 1.5)
    assert len(logs) == 2


def test_shared_unet_shapes_l1_and_ddpm() -> None:
    # Mode U-Net L1 : 1 canal, patchs 128 -> inférence 256
    unet_l1 = SharedUNet(in_channels=1, out_channels=1, base_channels=16, channel_mults=(1, 2, 4))
    x_patch = torch.randn(2, 1, 128, 128)
    x_full = torch.randn(1, 1, 256, 256)
    assert unet_l1(x_patch).shape == (2, 1, 128, 128)
    assert unet_l1(x_full).shape == (1, 1, 256, 256)

    # Mode DDPM : 2 canaux [x_t, y] + pas de temps t
    unet_ddpm = SharedUNet(in_channels=2, out_channels=1, base_channels=16, channel_mults=(1, 2, 4))
    t = torch.tensor([10, 50], dtype=torch.long)
    assert unet_ddpm(torch.randn(2, 2, 128, 128), t).shape == (2, 1, 128, 128)


def test_dataset_and_l1_smoke_run(tmp_path) -> None:
    import yaml
    from src.data.dataset import CTDenoisingDataset
    from src.train_l1 import train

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

    ds_tr = CTDenoisingDataset(cache_dir, "train", patch_size=128, is_train=True)
    noisy_t, clean_t, meta = ds_tr[0]
    assert noisy_t.shape == (1, 128, 128)
    assert clean_t.shape == (1, 128, 128)
    assert meta["dose"] in {"moderate", "low"}

    ds_val = CTDenoisingDataset(cache_dir, "val", patch_size=128, is_train=False)
    noisy_v, clean_v, _ = ds_val[0]
    assert noisy_v.shape == (1, 256, 256)
    assert clean_v.shape == (1, 256, 256)

    cfg = {
        "experiment_name": "smoke",
        "seed": 42,
        "data": {"cache_dir": str(cache_dir), "patch_size": 128, "dose_levels": ["moderate", "low"]},
        "model": {"in_channels": 1, "out_channels": 1, "base_channels": 8, "channel_mults": [1, 2, 4, 4], "num_res_blocks": 1, "dropout": 0.0},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "amp": False,
            "num_workers": 0,
            "checkpoint_every_minutes": 30,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "resume": False,
        },
        "fast_dev_run": {"enabled": True, "num_patients": 2, "epochs": 1},
    }
    cfg_path = tmp_path / "cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    train(cfg_path, fast_dev_run=True)
    assert (tmp_path / "ckpt" / "fast_dev_run" / "best.pt").exists()
    assert (tmp_path / "ckpt" / "fast_dev_run" / "history.json").exists()


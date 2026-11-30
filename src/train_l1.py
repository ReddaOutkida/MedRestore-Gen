"""Entraînement du U-Net de régression directe (perte L1) — référence non générative."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import CTDenoisingDataset
from src.metrics.image_metrics import compute_psnr_ssim
from src.models.unet import SharedUNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    l1_fn = nn.L1Loss()
    losses: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    with torch.no_grad():
        for noisy, clean, _ in val_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            pred = torch.clamp(model(noisy), 0.0, 1.0)
            losses.append(float(l1_fn(pred, clean).item()))

            pred_np = pred.cpu().numpy()
            clean_np = clean.cpu().numpy()
            for i in range(pred_np.shape[0]):
                p, s = compute_psnr_ssim(pred_np[i, 0], clean_np[i, 0], data_range=1.0)
                psnrs.append(p)
                ssims.append(s)

    return {
        "val_l1": float(np.mean(losses)),
        "val_psnr": float(np.mean(psnrs)),
        "val_ssim": float(np.mean(ssims)),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_psnr: float,
    gpu_seconds: float,
    history: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_psnr": best_val_psnr,
            "gpu_seconds": gpu_seconds,
            "history": history,
        },
        path,
    )


def train(
    config_path: str | Path,
    fast_dev_run: bool = False,
    seed_override: int | None = None,
    cache_dir_override: str | None = None,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(seed_override if seed_override is not None else cfg["seed"])
    set_seed(seed)

    dev_cfg = cfg.get("fast_dev_run", {})
    use_dev = fast_dev_run or bool(dev_cfg.get("enabled", False))
    max_patients = int(dev_cfg.get("num_patients", 2)) if use_dev else None
    epochs = int(dev_cfg.get("epochs", 1)) if use_dev else int(cfg["training"]["epochs"])

    data_cfg = cfg["data"]
    cache_dir = cache_dir_override if cache_dir_override is not None else data_cfg["cache_dir"]
    train_ds = CTDenoisingDataset(
        cache_dir=cache_dir,
        split="train",
        dose_levels=data_cfg["dose_levels"],
        patch_size=int(data_cfg["patch_size"]),
        is_train=True,
        max_patients=max_patients,
        seed=seed,
    )
    val_ds = CTDenoisingDataset(
        cache_dir=cache_dir,
        split="val",
        dose_levels=data_cfg["dose_levels"],
        patch_size=int(data_cfg["patch_size"]),
        is_train=False,
        max_patients=max_patients,
        seed=seed,
    )

    tr_cfg = cfg["training"]
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tr_cfg["amp"]) and device.type == "cuda"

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

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    l1_loss = nn.L1Loss()

    ckpt_dir = (
        Path(tr_cfg["checkpoint_dir"]) / "fast_dev_run"
        if use_dev
        else Path(tr_cfg["checkpoint_dir"]) / f"seed_{seed}"
    )
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    start_epoch = 0
    best_val_psnr = -1.0
    total_gpu_seconds = 0.0
    history: list[dict] = []

    if bool(tr_cfg.get("resume", True)) and last_ckpt.exists() and not use_dev:
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_psnr = float(ckpt["best_val_psnr"])
        total_gpu_seconds = float(ckpt.get("gpu_seconds", 0.0))
        history = list(ckpt.get("history", []))
        print(f"Reprise depuis {last_ckpt} à l'époque {start_epoch}")

    ckpt_interval_s = float(tr_cfg.get("checkpoint_every_minutes", 30)) * 60.0
    last_save_time = time.time()

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        train_losses: list[float] = []

        for noisy, clean, _ in train_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(noisy)
                loss = l1_loss(pred, clean)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

            if time.time() - last_save_time >= ckpt_interval_s:
                elapsed = time.time() - t0
                save_checkpoint(
                    last_ckpt, model, optimizer, scaler, epoch, best_val_psnr,
                    total_gpu_seconds + elapsed, history
                )
                last_save_time = time.time()

        epoch_seconds = time.time() - t0
        total_gpu_seconds += epoch_seconds
        val_metrics = evaluate_val(model, val_loader, device)

        row = {
            "epoch": epoch + 1,
            "train_l1": float(np.mean(train_losses)),
            **val_metrics,
            "gpu_seconds_total": round(total_gpu_seconds, 2),
        }
        history.append(row)
        print(
            f"[Seed {seed}] Époque {epoch + 1}/{epochs} | "
            f"train_l1={row['train_l1']:.4f} | val_l1={row['val_l1']:.4f} | "
            f"val_psnr={row['val_psnr']:.2f} | val_ssim={row['val_ssim']:.4f} | "
            f"temps_cumulé={total_gpu_seconds / 60:.1f} min"
        )

        save_checkpoint(
            last_ckpt, model, optimizer, scaler, epoch, best_val_psnr, total_gpu_seconds, history
        )
        if val_metrics["val_psnr"] > best_val_psnr:
            best_val_psnr = val_metrics["val_psnr"]
            save_checkpoint(
                best_ckpt, model, optimizer, scaler, epoch, best_val_psnr, total_gpu_seconds, history
            )

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(ckpt_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le U-Net L1 (référence non générative).")
    parser.add_argument("--config", default="configs/train_unet_l1.yaml")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    train(
        args.config,
        fast_dev_run=args.fast_dev_run,
        seed_override=args.seed,
        cache_dir_override=args.cache_dir,
    )


if __name__ == "__main__":
    main()

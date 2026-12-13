"""Entraînement des modèles de diffusion conditionnelle (A), résiduelle (B) et contours (C)."""

from __future__ import annotations

import argparse
import copy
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
from src.metrics.image_metrics import compute_metrics_with_body_mask
from src.models.diffusion import ConditionalDiffusion, to_diffusion_range
from src.models.unet import SharedUNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.data.copy_(b.data)


@torch.no_grad()
def evaluate_val_diffusion_loss(
    diffusion: ConditionalDiffusion,
    val_loader: DataLoader,
    device: torch.device,
    seed: int,
) -> float:
    """Évalue la perte MSE de diffusion sur validation avec des pas t reproductibles."""
    diffusion.eval()
    gen = torch.Generator(device=device).manual_seed(seed + 999)
    losses: list[float] = []
    for noisy, clean, _ in val_loader:
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        y = to_diffusion_range(noisy)
        x0 = to_diffusion_range(clean)
        target0 = x0 if diffusion.variant == "A" else (x0 - y)
        b = x0.shape[0]
        t = torch.randint(0, diffusion.timesteps, (b,), device=device, generator=gen)
        eps = torch.randn(target0.shape, device=device, dtype=target0.dtype, generator=gen)
        sqrt_ab = diffusion._extract(diffusion.sqrt_alphas_cumprod, t, target0.shape)
        sqrt_omab = diffusion._extract(diffusion.sqrt_one_minus_alphas_cumprod, t, target0.shape)
        state_t = sqrt_ab * target0 + sqrt_omab * eps
        eps_pred = diffusion.unet(torch.cat([state_t, y], dim=1), t)
        losses.append(float(torch.mean((eps_pred - eps) ** 2).item()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_val_ddim_subset(
    ema_diffusion: ConditionalDiffusion,
    val_ds: CTDenoisingDataset,
    device: torch.device,
    num_steps: int = 25,
    max_slices: int = 12,
    seed: int = 42,
) -> tuple[float, float]:
    """Échantillonnage DDIM rapide sur un sous-ensemble fixe de validation."""
    ema_diffusion.eval()
    indices = np.linspace(0, len(val_ds) - 1, min(max_slices, len(val_ds)), dtype=int)
    psnrs, ssims = [], []
    gen = torch.Generator(device=device).manual_seed(seed)

    noisy_batch = torch.stack([val_ds[int(i)][0] for i in indices], dim=0).to(device)
    clean_batch = torch.stack([val_ds[int(i)][1] for i in indices], dim=0).cpu().numpy()

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        preds = ema_diffusion.ddim_sample(noisy_batch, num_steps=num_steps, eta=0.0, generator=gen)
    preds_np = preds.float().cpu().numpy()

    for i in range(preds_np.shape[0]):
        m = compute_metrics_with_body_mask(preds_np[i, 0], clean_batch[i, 0])
        psnrs.append(m["psnr_body"])
        ssims.append(m["ssim_body"])
    return float(np.mean(psnrs)), float(np.mean(ssims))


def save_checkpoint(
    path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_loss: float,
    gpu_seconds: float,
    history: list[dict],
    variant: str,
    lambda_edge: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant": variant,
            "lambda_edge": lambda_edge,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "ema_state": ema_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "gpu_seconds": gpu_seconds,
            "history": history,
        },
        path,
    )


def train_diffusion(
    config_path: str | Path,
    variant: str = "A",
    fast_dev_run: bool = False,
    seed_override: int | None = None,
    cache_dir_override: str | None = None,
    lambda_edge_override: float | None = None,
    epochs_override: int | None = None,
    run_name_override: str | None = None,
) -> Path:
    variant = variant.upper()
    if variant not in ("A", "B", "C"):
        raise ValueError(f"Variante invalide : {variant} (attendu 'A', 'B' ou 'C')")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(seed_override if seed_override is not None else cfg["seed"])
    set_seed(seed)

    dev_cfg = cfg.get("fast_dev_run", {})
    use_dev = fast_dev_run or bool(dev_cfg.get("enabled", False))
    max_patients = int(dev_cfg.get("num_patients", 2)) if use_dev else None
    epochs = (
        int(dev_cfg.get("epochs", 1))
        if use_dev
        else int(epochs_override if epochs_override is not None else cfg["training"]["epochs"])
    )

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
        batch_size=8,
        shuffle=False,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tr_cfg["amp"]) and device.type == "cuda"

    m_cfg = cfg["model"]
    unet = SharedUNet(
        in_channels=int(m_cfg["in_channels"]),
        out_channels=int(m_cfg["out_channels"]),
        base_channels=int(m_cfg["base_channels"]),
        channel_mults=tuple(m_cfg["channel_mults"]),
        num_res_blocks=int(m_cfg["num_res_blocks"]),
        dropout=float(m_cfg["dropout"]),
        use_time_emb=True,
    ).to(device)

    diff_cfg = cfg["diffusion"]
    lambda_edge = (
        float(lambda_edge_override)
        if lambda_edge_override is not None
        else float(diff_cfg.get("lambda_edge", 0.0))
    )
    if variant != "C":
        lambda_edge = 0.0

    diffusion = ConditionalDiffusion(
        unet=unet,
        variant=variant,
        timesteps=int(diff_cfg["timesteps"]),
        schedule=str(diff_cfg["schedule"]),
        lambda_edge=lambda_edge,
    ).to(device)

    ema_unet = copy.deepcopy(unet).to(device)
    ema_unet.eval()
    ema_diffusion = ConditionalDiffusion(
        unet=ema_unet,
        variant=variant,
        timesteps=int(diff_cfg["timesteps"]),
        schedule=str(diff_cfg["schedule"]),
        lambda_edge=lambda_edge,
    ).to(device)

    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    default_name = f"variant_{variant}_seed_{seed}"
    if variant == "C" and run_name_override is None:
        default_name = f"variant_C_lam_{lambda_edge:g}_seed_{seed}"
    run_name = run_name_override if run_name_override is not None else default_name

    ckpt_dir = (
        Path(tr_cfg["checkpoint_dir"]) / f"fast_dev_run_{variant}"
        if use_dev
        else Path(tr_cfg["checkpoint_dir"]) / run_name
    )
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    start_epoch = 0
    best_val_loss = float("inf")
    total_gpu_seconds = 0.0
    history: list[dict] = []

    if bool(tr_cfg.get("resume", True)) and last_ckpt.exists() and not use_dev:
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        unet.load_state_dict(ckpt["model_state"])
        ema_unet.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        total_gpu_seconds = float(ckpt.get("gpu_seconds", 0.0))
        history = list(ckpt.get("history", []))
        print(f"Reprise {run_name} depuis {last_ckpt} à l'époque {start_epoch}")

    ema_decay = float(tr_cfg.get("ema_decay", 0.995))
    eval_sample_every = int(tr_cfg.get("eval_sample_every", 10))
    ddim_steps_val = min(int(diff_cfg.get("ddim_steps_val", 25)), 25)
    ckpt_interval_s = float(tr_cfg.get("checkpoint_every_minutes", 30)) * 60.0
    last_save_time = time.time()

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        unet.train()
        train_losses: list[float] = []

        for noisy, clean, _ in train_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss, _ = diffusion.training_loss(noisy, clean)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_unet, unet, ema_decay)
            train_losses.append(float(loss.item()))

            if time.time() - last_save_time >= ckpt_interval_s:
                elapsed = time.time() - t0
                save_checkpoint(
                    last_ckpt, unet, ema_unet, optimizer, scaler, epoch,
                    best_val_loss, total_gpu_seconds + elapsed, history, variant, lambda_edge,
                )
                last_save_time = time.time()

        epoch_seconds = time.time() - t0
        total_gpu_seconds += epoch_seconds
        val_loss = evaluate_val_diffusion_loss(ema_diffusion, val_loader, device, seed=seed)

        ddim_psnr, ddim_ssim = None, None
        if ((epoch + 1) % eval_sample_every == 0) or (epoch == epochs - 1):
            ddim_psnr, ddim_ssim = evaluate_val_ddim_subset(
                ema_diffusion, val_ds, device, num_steps=ddim_steps_val, seed=seed
            )

        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "train_mse": float(np.mean(train_losses)),
            "val_mse": val_loss,
            "val_psnr_body_ddim": ddim_psnr,
            "val_ssim_body_ddim": ddim_ssim,
            "gpu_seconds_total": round(total_gpu_seconds, 2),
        }
        history.append(row)

        ddim_msg = (
            f" | ddim{ddim_steps_val}_psnr_body={ddim_psnr:.2f}, ssim_body={ddim_ssim:.4f}"
            if ddim_psnr is not None
            else ""
        )
        lam_msg = f" | lambda={lambda_edge:g}" if variant == "C" else ""
        print(
            f"[Variante {variant}{lam_msg} | Seed {seed}] Époque {epoch + 1}/{epochs} | "
            f"train_loss={row['train_loss']:.5f} | val_mse={val_loss:.5f}{ddim_msg} | "
            f"temps_cumulé={total_gpu_seconds / 60:.1f} min",
            flush=True,
        )

        save_checkpoint(
            last_ckpt, unet, ema_unet, optimizer, scaler, epoch,
            best_val_loss, total_gpu_seconds, history, variant, lambda_edge,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                best_ckpt, unet, ema_unet, optimizer, scaler, epoch,
                best_val_loss, total_gpu_seconds, history, variant, lambda_edge,
            )

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(ckpt_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner DDPM (A), résiduel (B) ou contours (C).")
    parser.add_argument("--config", default="configs/train_diffusion.yaml")
    parser.add_argument("--variant", choices=["A", "B", "C"], required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lambda-edge", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    train_diffusion(
        args.config,
        variant=args.variant,
        fast_dev_run=args.fast_dev_run,
        seed_override=args.seed,
        cache_dir_override=args.cache_dir,
        lambda_edge_override=args.lambda_edge,
        epochs_override=args.epochs,
        run_name_override=args.run_name,
    )


if __name__ == "__main__":
    main()

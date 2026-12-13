"""Modèles de diffusion conditionnelle (A), résiduelle (B) et résiduelle + contours (C).

Formulation mathématique (dans l'intervalle normalisé [-1, 1]) :
- Conversion : x_0 = 2 * x_clean - 1,  y = 2 * y_noisy - 1.
- Calendrier de bruitage (cosinus par défaut, Nichol & Dhariwal 2021) sur T=1000 pas :
    alpha_bar_t = f(t) / f(0),  f(t) = cos(((t/T + s) / (1 + s)) * pi / 2)^2, s = 0.008.
- Variante (A) DDPM conditionnel :
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,  eps ~ N(0, I).
    Réseau eps_theta([x_t, y], t) -> perte MSE(eps, eps_theta).
- Variante (B) Diffusion résiduelle conditionnelle :
    Résidu cible r_0 = x_0 - y.
    r_t = sqrt(alpha_bar_t) * r_0 + sqrt(1 - alpha_bar_t) * eps.
    Réseau eps_theta([r_t, y], t) -> perte MSE(eps, eps_theta).
    Reconstruction : x_0_hat = clamp(y + r_0_hat, -1, 1).
- Variante (C) B + contrainte de préservation des contours (Sobel) :
    L_C = L_B + lambda * E[ alpha_bar_t * || |grad_Sobel(x_0_hat)| - |grad_Sobel(x_0)| ||_1 ].
    (Pondération par alpha_bar_t pour stabiliser les gradients aux grands pas t.)
- Échantillonnage DDIM (Song et al. 2021) sur S << T pas :
    permet de réduire le coût d'inférence d'un facteur 10 à 100 avec les mêmes poids.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def to_diffusion_range(x_01: torch.Tensor) -> torch.Tensor:
    """Convertit [0, 1] -> [-1, 1]."""
    return x_01 * 2.0 - 1.0


def from_diffusion_range(x_m11: torch.Tensor) -> torch.Tensor:
    """Convertit [-1, 1] -> [0, 1] avec écrêtage."""
    return torch.clamp((x_m11 + 1.0) * 0.5, 0.0, 1.0)


def make_beta_schedule(
    timesteps: int = 1000,
    schedule: Literal["cosine", "linear"] = "cosine",
) -> torch.Tensor:
    """Construit le calendrier des variances beta_t pour t = 0..T-1."""
    if schedule == "linear":
        scale = 1000.0 / timesteps
        return torch.linspace(scale * 1e-4, scale * 0.02, timesteps, dtype=torch.float64)
    if schedule == "cosine":
        s = 0.008
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
        alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, min=1e-5, max=0.999)
    raise ValueError(f"Calendrier inconnu: {schedule}")


class SobelEdgeLoss(nn.Module):
    """Perte L1 différentiable sur la norme des gradients de Sobel."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 8.0
        self.register_buffer("kernel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", ky.view(1, 1, 3, 3))

    def gradient_magnitude(self, img: torch.Tensor) -> torch.Tensor:
        img_f = img.float()
        kx = self.kernel_x.to(device=img_f.device, dtype=img_f.dtype)
        ky = self.kernel_y.to(device=img_f.device, dtype=img_f.dtype)
        gx = F.conv2d(img_f, kx, padding=1)
        gy = F.conv2d(img_f, ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diff = torch.abs(self.gradient_magnitude(pred_01) - self.gradient_magnitude(target_01))
        per_sample = diff.mean(dim=(1, 2, 3))
        if sample_weights is not None:
            per_sample = per_sample * sample_weights.float()
        return per_sample.mean()


class ConditionalDiffusion(nn.Module):
    """Encapsule l'entraînement (A, B ou C) et l'échantillonnage DDIM autour d'un SharedUNet."""

    def __init__(
        self,
        unet: nn.Module,
        variant: Literal["A", "B", "C"] = "A",
        timesteps: int = 1000,
        schedule: Literal["cosine", "linear"] = "cosine",
        lambda_edge: float = 0.0,
    ) -> None:
        super().__init__()
        if variant not in ("A", "B", "C"):
            raise ValueError(f"variant doit être 'A', 'B' ou 'C', reçu {variant}")
        self.unet = unet
        self.variant = variant
        self.timesteps = int(timesteps)
        self.schedule = schedule
        self.lambda_edge = float(lambda_edge)
        self.sobel_loss = SobelEdgeLoss() if variant == "C" else None

        betas = make_beta_schedule(self.timesteps, schedule=schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float()
        )

    def _extract(self, coeff: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        out = coeff.gather(0, t)
        return out.view(t.shape[0], *([1] * (len(shape) - 1)))

    def predict_x0_from_eps(
        self,
        state_t: torch.Tensor,
        y_m11: torch.Tensor,
        t: torch.Tensor,
        eps_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruit la cible diffusée estimée et l'image x0_hat dans [-1, 1]."""
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, state_t.shape).clamp(min=1e-5)
        sqrt_omab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, state_t.shape)
        target0_hat = (state_t - sqrt_omab * eps_pred) / sqrt_ab
        if self.variant == "A":
            x0_hat = torch.clamp(target0_hat, -1.0, 1.0)
            target0_clamped = x0_hat
        else:
            # Variantes B et C : formulation résiduelle r0 = x0 - y
            x0_hat = torch.clamp(y_m11 + target0_hat, -1.0, 1.0)
            target0_clamped = x0_hat - y_m11
        return target0_clamped, x0_hat

    def training_loss(
        self,
        noisy_01: torch.Tensor,
        clean_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcule la perte (MSE sur epsilon + terme Sobel pondéré pour C)."""
        y = to_diffusion_range(noisy_01)
        x0 = to_diffusion_range(clean_01)
        target0 = x0 if self.variant == "A" else (x0 - y)

        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0.device, dtype=torch.long)
        eps = torch.randn_like(target0)

        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, target0.shape)
        sqrt_omab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, target0.shape)
        state_t = sqrt_ab * target0 + sqrt_omab * eps

        model_in = torch.cat([state_t, y], dim=1)
        eps_pred = self.unet(model_in, t)
        loss_mse = F.mse_loss(eps_pred.float(), eps.float())

        # Calcul de x0_hat et perte Sobel en float32 pour éviter tout dépassement float16 (AMP)
        with torch.amp.autocast(device_type=x0.device.type, enabled=False):
            _, x0_hat_m11 = self.predict_x0_from_eps(state_t.float(), y.float(), t, eps_pred.float())
            x0_hat_01 = from_diffusion_range(x0_hat_m11)

            loss = loss_mse
            if self.variant == "C" and self.sobel_loss is not None and self.lambda_edge > 0.0:
                ab_t = self.alphas_cumprod.gather(0, t).float()
                # Appliquer Sobel uniquement quand le signal domine suffisamment (alpha_bar >= 0.1)
                # afin d'éviter la division instable par sqrt(alpha_bar) -> 0 près de t = T.
                weights = torch.where(ab_t >= 0.1, ab_t, torch.zeros_like(ab_t))
                loss_edge = self.sobel_loss(x0_hat_01, clean_01.float(), sample_weights=weights)
                loss = loss_mse + self.lambda_edge * loss_edge

        return loss, x0_hat_01

    @torch.no_grad()
    def ddim_sample(
        self,
        noisy_01: torch.Tensor,
        num_steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Échantillonnage DDIM conditionné par noisy_01 -> coupe restaurée dans [0, 1]."""
        y = to_diffusion_range(noisy_01)
        b, _, h, w = y.shape
        device = y.device

        step_indices = torch.linspace(
            0, self.timesteps - 1, steps=num_steps, device=device
        ).round().long()
        step_indices = torch.unique_consecutive(step_indices)
        times = torch.flip(step_indices, dims=[0])

        state_t = torch.randn((b, 1, h, w), device=device, dtype=y.dtype, generator=generator)

        for idx, t_val in enumerate(times):
            t = torch.full((b,), int(t_val.item()), device=device, dtype=torch.long)
            eps_pred = self.unet(torch.cat([state_t, y], dim=1), t)
            target0_clamped, x0_hat = self.predict_x0_from_eps(state_t, y, t, eps_pred)

            if idx == len(times) - 1:
                return from_diffusion_range(x0_hat)

            t_prev_val = int(times[idx + 1].item())
            t_prev = torch.full((b,), t_prev_val, device=device, dtype=torch.long)

            ab_t = self._extract(self.alphas_cumprod, t, state_t.shape)
            ab_prev = self._extract(self.alphas_cumprod, t_prev, state_t.shape)

            sqrt_omab_t = torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-8))
            eps_eff = (state_t - torch.sqrt(ab_t) * target0_clamped) / sqrt_omab_t

            sigma_t = 0.0
            if eta > 0.0:
                sigma_t = eta * torch.sqrt(
                    torch.clamp((1.0 - ab_prev) / (1.0 - ab_t) * (1.0 - ab_t / ab_prev), min=0.0)
                )

            dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma_t**2, min=0.0)) * eps_eff
            noise = 0.0
            if eta > 0.0:
                noise = sigma_t * torch.randn(
                    state_t.shape, device=device, dtype=state_t.dtype, generator=generator
                )
            state_t = torch.sqrt(ab_prev) * target0_clamped + dir_xt + noise

        return from_diffusion_range(y)

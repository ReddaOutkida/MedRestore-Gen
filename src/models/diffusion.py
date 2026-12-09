"""Modèles de diffusion conditionnelle (A) et résiduelle (B) avec échantillonnage DDIM.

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


class ConditionalDiffusion(nn.Module):
    """Encapsule l'entraînement (A ou B) et l'échantillonnage DDIM autour d'un SharedUNet."""

    def __init__(
        self,
        unet: nn.Module,
        variant: Literal["A", "B"] = "A",
        timesteps: int = 1000,
        schedule: Literal["cosine", "linear"] = "cosine",
    ) -> None:
        super().__init__()
        if variant not in ("A", "B"):
            raise ValueError(f"variant doit être 'A' ou 'B', reçu {variant}")
        self.unet = unet
        self.variant = variant
        self.timesteps = int(timesteps)
        self.schedule = schedule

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
            x0_hat = torch.clamp(y_m11 + target0_hat, -1.0, 1.0)
            target0_clamped = x0_hat - y_m11
        return target0_clamped, x0_hat

    def training_loss(
        self,
        noisy_01: torch.Tensor,
        clean_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcule la perte MSE sur le bruit epsilon (variante A ou B).

        Retourne (loss, x0_hat_01) pour compatibilité directe avec les contraintes
        additionnelles (ex. gradients de Sobel en Phase 3).
        """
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
        loss = F.mse_loss(eps_pred, eps)

        _, x0_hat = self.predict_x0_from_eps(state_t, y, t, eps_pred)
        return loss, from_diffusion_range(x0_hat)

    @torch.no_grad()
    def ddim_sample(
        self,
        noisy_01: torch.Tensor,
        num_steps: int = 25,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Échantillonnage DDIM conditionné par noisy_01 -> coupe restaurée dans [0, 1]."""
        y = to_diffusion_range(noisy_01)
        b, _, h, w = y.shape
        device = y.device

        # Sous-séquence uniforme de S pas dans [0, T-1], parcourue à rebours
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

            # Recalcule eps effectif cohérent avec l'écrêtage de target0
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

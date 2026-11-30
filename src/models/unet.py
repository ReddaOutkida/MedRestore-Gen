"""Architecture U-Net partagée entre la régression L1 et les modèles de diffusion (A, B, C)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Encodage sinusoïdal du pas de diffusion t."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Bloc résiduel GroupNorm + SiLU + Conv2d avec injection optionnelle du pas t."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int | None = None,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch) if time_dim is not None else None
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Auto-attention spatiale efficace en mémoire au goulot d'étranglement."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) doit être divisible par num_heads ({num_heads})")
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        qkv = qkv.view(b, 3, self.num_heads, self.head_dim, h * w).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, heads, H*W, head_dim)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(2, 3).reshape(b, c, h, w)
        return x + self.proj(attn_out)


class SharedUNet(nn.Module):
    """U-Net entièrement convolutionnel partagé entre U-Net L1 (in=1) et DDPM (in=2).

    Toutes les couches internes (blocs résiduels, attention goulot, encodeur/décodeur)
    sont identiques afin d'isoler rigoureusement l'apport de la diffusion.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] | list[int] = (1, 2, 4),
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        use_time_emb: bool = True,
    ) -> None:
        super().__init__()
        self.use_time_emb = use_time_emb
        time_dim = base_channels * 4 if use_time_emb else None
        if use_time_emb:
            assert time_dim is not None
            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmbedding(base_channels),
                nn.Linear(base_channels, time_dim),
                nn.SiLU(),
                nn.Linear(time_dim, time_dim),
            )
        else:
            self.time_mlp = None

        self.in_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Encodeur
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels: list[int] = [base_channels]
        ch = base_channels
        for idx, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                level_blocks.append(ResBlock(ch, out_ch, time_dim=time_dim, dropout=dropout))
                ch = out_ch
                skip_channels.append(ch)
            self.down_blocks.append(level_blocks)
            if idx < len(channel_mults) - 1:
                self.downsamples.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))
                skip_channels.append(ch)
            else:
                self.downsamples.append(nn.Identity())

        # Goulot d'étranglement
        self.mid_block1 = ResBlock(ch, ch, time_dim=time_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(ch, num_heads=4)
        self.mid_block2 = ResBlock(ch, ch, time_dim=time_dim, dropout=dropout)

        # Décodeur
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for idx, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                level_blocks.append(ResBlock(ch + skip_ch, out_ch, time_dim=time_dim, dropout=dropout))
                ch = out_ch
            self.up_blocks.append(level_blocks)
            if idx > 0:
                self.upsamples.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        nn.Conv2d(ch, ch, kernel_size=3, padding=1),
                    )
                )
            else:
                self.upsamples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(min(8, ch), ch)
        self.out_conv = nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        if self.time_mlp is not None:
            if t is None:
                t = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)
            t_emb = self.time_mlp(t)
        else:
            t_emb = None

        h = self.in_conv(x)
        skips: list[torch.Tensor] = [h]

        for level_blocks, down in zip(self.down_blocks, self.downsamples):
            for block in level_blocks:
                h = block(h, t_emb)
                skips.append(h)
            if not isinstance(down, nn.Identity):
                h = down(h)
                skips.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for level_blocks, up in zip(self.up_blocks, self.upsamples):
            for block in level_blocks:
                h = torch.cat([h, skips.pop()], dim=1)
                h = block(h, t_emb)
            if not isinstance(up, nn.Identity):
                h = up(h)

        return self.out_conv(F.silu(self.out_norm(h)))

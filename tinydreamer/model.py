"""The denoiser (a small U-Net) and the diffusion process (DDPM), written from scratch in PyTorch.

Training takes a clean sprite x0, picks a random step t, mixes in noise to get x_t, and teaches the U-Net to say
which noise was added. Drawing starts from pure noise and removes a little of the predicted noise at every step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    channels: int = 64  # width of the first level; the next levels are 2x and 2x that
    levels: tuple[int, ...] = (1, 2, 2)  # 32 -> 16 -> 8 pixels
    attention_at: tuple[int, ...] = (8,)  # self-attention at these resolutions
    blocks: int = 2  # residual blocks per level
    steps: int = 1000  # diffusion steps
    dropout: float = 0.1

    @staticmethod
    def tiny() -> "Config":
        """Small enough to train on a laptop CPU in minutes."""
        return Config(channels=24, levels=(1, 2, 2), attention_at=(8,), blocks=1, steps=400, dropout=0.0)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sine and cosine of the step number at many frequencies, as in the Transformer."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(min(8, cout), cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.out(y.transpose(1, 2).reshape(b, c, h, w))


class UNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        ch = cfg.channels
        tdim = ch * 4
        self.cfg = cfg
        self.time = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)

        self.down = nn.ModuleList()
        skips = [ch]
        cur, res = ch, 32
        for i, mult in enumerate(cfg.levels):
            for _ in range(cfg.blocks):
                block = nn.ModuleList([ResBlock(cur, ch * mult, tdim, cfg.dropout)])
                cur = ch * mult
                if res in cfg.attention_at:
                    block.append(Attention(cur))
                self.down.append(block)
                skips.append(cur)
            if i < len(cfg.levels) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(cur, cur, 3, stride=2, padding=1)]))
                skips.append(cur)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, cfg.dropout), Attention(cur), ResBlock(cur, cur, tdim, cfg.dropout)])

        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(cfg.levels))):
            for _ in range(cfg.blocks + 1):
                block = nn.ModuleList([ResBlock(cur + skips.pop(), ch * mult, tdim, cfg.dropout)])
                cur = ch * mult
                if res in cfg.attention_at:
                    block.append(Attention(cur))
                self.up.append(block)
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cur, cur, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(min(8, cur), cur), nn.SiLU(), nn.Conv2d(cur, 3, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time(timestep_embedding(t, self.cfg.channels))
        h = self.inp(x)
        hs = [h]
        for block in self.down:
            if isinstance(block[0], ResBlock):
                h = block[0](h, temb)
                for extra in block[1:]:
                    h = extra(h)
            else:
                h = block[0](h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, temb)), temb)
        for block in self.up:
            if isinstance(block[0], ResBlock):
                h = block[0](torch.cat([h, hs.pop()], dim=1), temb)
                for extra in block[1:]:
                    h = extra(h)
            else:
                h = block[1](block[0](h))
        return self.out(h)


class Diffusion:
    """The noise schedule and the two directions: adding noise (training) and removing it (drawing)."""

    def __init__(self, steps: int, device: torch.device | str = "cpu"):
        self.steps = steps
        # Cosine schedule (Nichol and Dhariwal 2021): keeps some signal longer than a linear one at 32x32.
        s = 0.008
        x = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
        abar = torch.cos(((x / steps) + s) / (1 + s) * math.pi / 2) ** 2
        abar = abar / abar[0]
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.betas = betas.float().to(device)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t), noise)

    @torch.no_grad()
    def sample(self, model: nn.Module, n: int, generator: torch.Generator | None = None, keep_every: int = 0, device="cpu"):
        """Draw n sprites in [-1, 1]. With keep_every > 0, also return the picture every that many steps."""
        x = torch.randn(n, 3, 32, 32, generator=generator, device=device)
        frames = []
        for i in reversed(range(self.steps)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            eps = model(x, t)
            abar = self.abar[i]
            abar_prev = self.abar[i - 1] if i > 0 else torch.tensor(1.0, device=x.device)
            # The clean picture the model believes in, kept inside the range real pictures have ("clipped DDPM").
            x0 = ((x - (1 - abar).sqrt() * eps) / abar.sqrt()).clamp(-1, 1)
            # The mean of the step back, written with that clean picture (Ho et al. 2020, equation 7).
            beta = self.betas[i]
            mean = (abar_prev.sqrt() * beta / (1 - abar)) * x0 + (self.alphas[i].sqrt() * (1 - abar_prev) / (1 - abar)) * x
            if i > 0:
                var = beta * (1 - abar_prev) / (1 - abar)  # the posterior variance
                x = mean + var.sqrt() * torch.randn(x.shape, generator=generator, device=device)
            else:
                x = mean
            if keep_every and (i % keep_every == 0 or i == self.steps - 1):
                frames.append(x.clamp(-1, 1).cpu())
        return x.clamp(-1, 1), frames


def to_images(x: torch.Tensor):
    """Model space [-1, 1] to uint8 pictures of shape (n, 32, 32, 3)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def from_images(images) -> torch.Tensor:
    """uint8 pictures (n, 32, 32, 3) to model space [-1, 1], shape (n, 3, 32, 32)."""
    return torch.as_tensor(images).permute(0, 3, 1, 2).float() / 127.5 - 1

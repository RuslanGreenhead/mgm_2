"""Shared image denoiser/generator and a warmup-compatible tangent critic."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import expected_rgb, tangent


def _groups(channels: int) -> int:
    return min(32, channels) if channels % min(32, channels) == 0 else 1


class ResBlock(nn.Module):
    def __init__(self, channels: int, out: int, time_width: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(channels), channels)
        self.conv1 = nn.Conv2d(channels, out, 3, padding=1)
        self.time = nn.Linear(time_width, out)
        self.norm2 = nn.GroupNorm(_groups(out), out)
        self.conv2 = nn.Conv2d(out, out, 3, padding=1)
        self.skip = nn.Conv2d(channels, out, 1) if channels != out else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time):
        h = self.conv1(F.silu(self.norm1(x))) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.conv2(self.dropout(F.silu(self.norm2(h))))


class Attention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        weights = torch.softmax(torch.bmm(q.transpose(1, 2), k) / math.sqrt(c), -1)
        return x + self.proj(torch.bmm(v, weights.transpose(1, 2)).reshape(b, c, h, w))


class ImageUNet(nn.Module):
    """R-WGF-sized U-Net family: multipliers 1,2,2,2; two blocks per scale."""

    def __init__(self, base: int = 128, dropout: float = 0.1):
        super().__init__()
        if base < 8:
            raise ValueError("base must be at least 8")
        tw = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(base, tw), nn.SiLU(), nn.Linear(tw, tw))
        self.stem = nn.Conv2d(3, base, 3, padding=1)
        widths = [base, base * 2, base * 2, base * 2]
        self.down_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        current = base
        for i, width in enumerate(widths):
            blocks = nn.ModuleList([ResBlock(current, width, tw, dropout),
                                    ResBlock(width, width, tw, dropout)])
            self.down_blocks.append(blocks)
            current = width
            if i < 3:
                self.downsample.append(nn.Conv2d(width, width, 3, stride=2, padding=1))
        self.attn = Attention(current)  # One attention resolution: 4x4.
        self.middle = ResBlock(current, current, tw, dropout)
        self.up_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i in reversed(range(4)):
            width = widths[i]
            self.up_blocks.append(nn.ModuleList([
                ResBlock(current + width, width, tw, dropout),
                ResBlock(width, width, tw, dropout)]))
            current = width
            if i:
                self.upsample.append(nn.Conv2d(width, width, 3, padding=1))
        self.out_norm = nn.GroupNorm(_groups(base), base)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(len(x))
        half = self.stem.out_channels // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / max(half - 1, 1))
        phase = sigma.float().clamp_min(1e-4).log()[:, None] * freq[None]
        emb = torch.cat((phase.sin(), phase.cos()), 1).to(x.dtype)
        if emb.shape[1] < self.stem.out_channels:
            emb = F.pad(emb, (0, self.stem.out_channels - emb.shape[1]))
        t = self.time_mlp(emb)
        h = self.stem(x)
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, t)
            skips.append(h)
            if i < 3:
                h = self.downsample[i](h)
        h = self.middle(self.attn(h), t)
        for j, blocks in enumerate(self.up_blocks):
            h = torch.cat((h, skips[-1 - j]), 1)
            for block in blocks:
                h = block(h, t)
            if j < 3:
                h = self.upsample[j](F.interpolate(h, scale_factor=2, mode="nearest"))
        return F.silu(self.out_norm(h))


def logistic_probabilities(mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Truncated discretized logistic mass on the 256 integer bins."""
    centers = torch.arange(256, device=mean.device, dtype=torch.float32)[None, None, :, None, None]
    location = (mean.float() + 1) * 127.5
    scale = scale.float().clamp(0.5, 8)
    upper = torch.sigmoid((centers + 0.5 - location[:, :, None]) / scale[:, :, None])
    lower = torch.sigmoid((centers - 0.5 - location[:, :, None]) / scale[:, :, None])
    middle = (upper - lower).clamp_min(0)[:, :, 1:-1]
    masses = torch.cat((upper[:, :, :1], middle, 1 - lower[:, :, -1:]), dim=2)
    masses = masses.clamp_min(1e-12)
    return masses / masses.sum(2, keepdim=True)


class Generator(nn.Module):
    def __init__(self, base: int = 128, dropout: float = 0.1,
                 sigma_data: float = 0.5, sigma_init: float = 2.5):
        super().__init__()
        self.backbone = ImageUNet(base, dropout)
        self.head = nn.Conv2d(base, 6, 3, padding=1)
        self.sigma_data = sigma_data
        self.sigma_init = sigma_init

    def denoise(self, noisy: torch.Tensor, sigma: torch.Tensor):
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=noisy.dtype).reshape(-1, 1, 1, 1)
        if len(sigma) == 1:
            sigma = sigma.expand(len(noisy), -1, -1, -1)
        scale = (sigma.square() + self.sigma_data ** 2).sqrt()
        features = self.backbone(noisy / scale, sigma[:, 0, 0, 0])
        raw_mean, raw_scale = self.head(features).chunk(2, 1)
        mean = self.sigma_data ** 2 / scale.square() * noisy + sigma * self.sigma_data / scale * raw_mean
        logistic_scale = 0.5 + 7.5 * torch.sigmoid(raw_scale)
        return mean, logistic_scale, features

    def forward(self, noise: torch.Tensor, sigma: torch.Tensor | None = None):
        if sigma is not None:
            return self.denoise(noise, sigma)
        mean, scale, _ = self.denoise(self.sigma_init * noise, self.sigma_init)
        return logistic_probabilities(mean, scale).sqrt()


class Critic(nn.Module):
    def __init__(self, base: int = 128, dropout: float = 0.1,
                 sigma_data: float = 0.5, sigma_init: float = 2.5):
        super().__init__()
        self.denoiser = Generator(base, dropout, sigma_data, sigma_init)
        self.residual = nn.Conv2d(base, 3 * 256, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, time: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        rgb = expected_rgb(point)
        mean, scale, features = self.denoiser.denoise(rgb, time + 0.002)
        denoised = logistic_probabilities(mean, scale).sqrt()
        b, _, _, h, w = point.shape
        correction = self.residual(features).reshape(b, 3, 256, h, w)
        return tangent(point, denoised - point + correction)

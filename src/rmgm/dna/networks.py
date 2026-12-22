"""Sequence networks for conditional R-MGM promoter generation."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import from_logits, tangent


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.conv = nn.Conv1d(width, width, 9, padding=4 * dilation, dilation=dilation)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.conv(self.norm(x)))


class SequenceCNN(nn.Module):
    def __init__(self, input_channels: int, width: int = 256, blocks: int = 20):
        super().__init__()
        if blocks < 1 or width < 4:
            raise ValueError("width and blocks must be positive")
        self.stem = nn.Conv1d(input_channels, width, 9, padding=4)
        dilations = (1, 1, 4, 16, 64)
        self.blocks = nn.Sequential(*(ResidualBlock(width, dilations[i % 5]) for i in range(blocks)))
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 4, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.stem(features.transpose(1, 2))
        return self.head(self.blocks(h)).transpose(1, 2)


class Generator(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 20):
        super().__init__()
        self.net = SequenceCNN(5, width, blocks)

    def forward(self, noise: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        return from_logits(self.net(torch.cat((noise, signal), dim=-1)))


def noise_features(sigma: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """Fourier features of log noise, shared by the EDM generator and critic."""
    phase = 2 * math.pi * torch.log(sigma.clamp_min(1e-4)) / 4 * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


class EDMGenerator(nn.Module):
    """EDM-preconditioned DNA denoiser, evaluated at fixed sigma for generation."""

    def __init__(self, width: int = 256, blocks: int = 20,
                 sigma_data: float = 0.5, sigma_init: float = 2.5):
        super().__init__()
        self.net = SequenceCNN(21, width, blocks)
        self.register_buffer("frequencies", 2.0 ** torch.arange(8))
        self.sigma_data = float(sigma_data)
        self.sigma_init = float(sigma_init)

    def denoise(self, noisy: torch.Tensor, sigma: torch.Tensor,
                signal: torch.Tensor) -> torch.Tensor:
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=noisy.dtype).reshape(-1, 1, 1)
        if sigma.shape[0] == 1:
            sigma = sigma.expand(len(noisy), -1, -1)
        sd2 = self.sigma_data ** 2
        scale = (sigma.square() + sd2).sqrt()
        features = noise_features(sigma, self.frequencies.to(noisy)).expand(-1, noisy.shape[1], -1)
        raw = self.net(torch.cat((noisy / scale, signal, features), dim=-1))
        return sd2 / scale.square() * noisy + sigma * self.sigma_data / scale * raw

    def forward(self, noise: torch.Tensor, signal: torch.Tensor,
                sigma: torch.Tensor | None = None) -> torch.Tensor:
        if sigma is not None:
            return self.denoise(noise, sigma, signal)
        denoised = self.denoise(self.sigma_init * noise, self.sigma_init, signal)
        # EDM predicts in ambient space; map its output onto the DNA manifold.
        positive = F.softplus(denoised, beta=10)
        return F.normalize(positive, dim=-1)


class EDMCritic(nn.Module):
    """EDM denoiser reused as a time-conditioned tangent displacement field."""

    def __init__(self, width: int = 256, blocks: int = 20, sigma_data: float = 0.5):
        super().__init__()
        self.denoiser = EDMGenerator(width, blocks, sigma_data)

    def forward(self, time: torch.Tensor, point: torch.Tensor,
                signal: torch.Tensor) -> torch.Tensor:
        denoised = self.denoiser.denoise(point, time + 0.002, signal)
        return tangent(point, denoised - point)


class Critic(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 20, frequencies: int = 8):
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(frequencies))
        self.net = SequenceCNN(5 + 2 * frequencies, width, blocks)

    def forward(self, time: torch.Tensor, point: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        phase = 2 * math.pi * time * self.frequencies.to(time)
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        features = features.expand(-1, point.shape[1], -1)
        raw = self.net(torch.cat((point, signal, features), dim=-1))
        return tangent(point, raw)

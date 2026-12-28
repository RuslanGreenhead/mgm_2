"""Square-root simplex geometry; category is dimension 2 of [B,3,256,H,W]."""

import torch
from torch.nn import functional as F


def target(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels.long(), 256).permute(0, 1, 4, 2, 3).float()


def tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return v - (x * v).sum(2, keepdim=True) * x


def normalize_positive(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.clamp_min(1e-12), dim=2)


def path(start: torch.Tensor, end: torch.Tensor, time: torch.Tensor):
    """Shortest positive-orthant geodesic and velocity at a shared image time."""
    dot = (start * end).sum(2, keepdim=True).clamp(0, 1)
    orth = end - dot * start
    radius = orth.square().sum(2, keepdim=True).sqrt()
    angle = torch.atan2(radius, dot)
    direction = orth / radius.clamp_min(1e-8)
    phase = time * angle
    point = torch.cos(phase) * start + torch.sin(phase) * direction
    velocity = angle * (-torch.sin(phase) * start + torch.cos(phase) * direction)
    return normalize_positive(point), tangent(point, velocity)


def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(2).mean()


def decode(x: torch.Tensor) -> torch.Tensor:
    return x.argmax(2).to(torch.uint8)


def expected_rgb(x: torch.Tensor) -> torch.Tensor:
    bins = torch.linspace(-1, 1, 256, device=x.device, dtype=x.dtype)
    return (x.square() * bins[None, None, :, None, None]).sum(2)

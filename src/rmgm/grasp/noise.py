"""Critic-only tangent perturbations and product-metric parallel transport."""

import torch

from .geometry import exp


def perturb_critic_observation(r, p, velocity, folded_time, rng, scale):
    if scale < 0:
        raise ValueError("Critic noise scale must be nonnegative")
    if scale == 0:
        return r, p, velocity
    amplitude = scale * torch.sqrt((4 * folded_time * (1 - folded_time)).clamp_min(0))
    delta_r = torch.randn(velocity[:, :3].shape, device=r.device, dtype=r.dtype, generator=rng) * amplitude
    delta_p = torch.randn(velocity[:, 3:].shape, device=p.device, dtype=p.dtype, generator=rng) * amplitude
    rotation = exp(delta_r)
    noisy_r = r @ rotation
    # For the bi-invariant SO(3) metric, body coordinates transport by Ad_{exp(-delta/2)}.
    transported_r = (exp(-0.5 * delta_r) @ velocity[:, :3, None]).squeeze(-1)
    return noisy_r, p + delta_p, torch.cat((transported_r, velocity[:, 3:]), -1)

"""Shared SDF pose backbone and manifold EDM initialization for R-MGM."""

import math

import torch
from torch import nn

from rmgm.grasp.geometry import exp, log, prior


class SDFEncoder(nn.Module):
    """The four convolution blocks of the released RMF-MT grasp encoder."""

    def __init__(self):
        super().__init__()
        channels = (1, 32, 64, 128, 256)
        layers = []
        for left, right in zip(channels[:-1], channels[1:]):
            layers.extend((nn.Conv3d(left, right, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2)))
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, sdf):
        if sdf.ndim == 4:
            sdf = sdf[:, None]
        return self.pool(self.layers(sdf)).flatten(1)


class PoseDenoiser(nn.Module):
    """An RMF-MT-size SDF MLP with an EDM-style pose denoising wrapper."""

    def __init__(self, width=512, depth=4, sigma_data=0.5):
        super().__init__()
        self.sigma_data = sigma_data
        self.encoder = SDFEncoder()
        self.input = nn.Linear(256 + 9 + 3 + 1 + 1, width)
        self.hidden = nn.Sequential(nn.ReLU(), *[layer for _ in range(depth)
                                                  for layer in (nn.Linear(width, width), nn.ReLU())])
        self.output = nn.Linear(width, 6)

    def forward(self, rotation, translation, sigma, sdf, scale):
        sigma = torch.as_tensor(sigma, dtype=translation.dtype, device=translation.device).reshape(-1, 1)
        sigma = sigma.expand(len(translation), 1)
        sd = self.sigma_data
        c_skip = sd * sd / (sigma.square() + sd * sd)
        c_out = sigma * sd / torch.sqrt(sigma.square() + sd * sd)
        c_in = torch.rsqrt(sigma.square() + sd * sd)
        features = self.encoder(sdf)
        x = torch.cat((features, rotation.flatten(1), c_in * translation,
                       scale.reshape(-1, 1), 0.25 * sigma.log()), -1)
        raw = self.output(self.hidden(self.input(x)))
        return rotation @ exp(c_out * raw[:, :3]), c_skip * translation + c_out * raw[:, 3:]


class DirectPoseGenerator(nn.Module):
    """One-step SDF-conditioned residual map from the RFM pose prior."""

    def __init__(self, width=512, depth=4):
        super().__init__()
        self.encoder = SDFEncoder()
        self.input = nn.Linear(256 + 9 + 3 + 1, width)
        self.hidden = nn.Sequential(nn.ReLU(), *[layer for _ in range(depth)
                                                  for layer in (nn.Linear(width, width), nn.ReLU())])
        self.output = nn.Linear(width, 6)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, rotation, translation, sdf, scale):
        x = torch.cat((self.encoder(sdf), rotation.flatten(1), translation,
                       scale.reshape(-1, 1)), -1)
        delta = self.output(self.hidden(self.input(x)))
        return rotation @ exp(delta[:, :3]), translation + delta[:, 3:]


class DirectPoseCritic(nn.Module):
    """SDF-conditioned tangent field, independent of the direct generator."""

    def __init__(self, width=512, depth=4):
        super().__init__()
        self.encoder = SDFEncoder()
        self.input = nn.Linear(256 + 9 + 3 + 1 + 1, width)
        self.hidden = nn.Sequential(nn.ReLU(), *[layer for _ in range(depth)
                                                  for layer in (nn.Linear(width, width), nn.ReLU())])
        self.output = nn.Linear(width, 6)

    def forward(self, rotation, translation, folded_time, sdf, scale):
        x = torch.cat((self.encoder(sdf), rotation.flatten(1), translation,
                       scale.reshape(-1, 1), folded_time), -1)
        return self.output(self.hidden(self.input(x)))


def make_mgm_model(method, width):
    """Construct the generator saved by an R-MGM checkpoint."""
    return DirectPoseGenerator(width) if method == "mgm_matched_prior" else PoseDenoiser(width)


def draw_mgm(method, model, sdf, scale, rng):
    """Draw from the method's explicit pose prior and apply one model call."""
    if method == "mgm_matched_prior":
        rotation, translation = prior(len(sdf), rng, sdf.device, sdf.dtype)
        return model(rotation, translation, sdf, scale)
    return generator(model, sdf, scale, rng)


def predict_mgm_critic(method, critic, rotation, translation, folded_time, sdf, scale):
    if method == "mgm_matched_prior":
        return critic(rotation, translation, folded_time, sdf, scale)
    return critic_residual(critic, rotation, translation, folded_time, sdf, scale)


def folded_edm_sigma(batch, device, rng, sigma_max=2.5):
    """Reflect EDM log noise at log(sigma_max), as in MGM Appendix C.3."""
    normal = -1.2 + 1.2 * torch.randn(batch, 1, device=device, generator=rng)
    ceiling = math.log(sigma_max)
    return torch.exp(torch.where(normal <= ceiling, normal, 2 * ceiling - normal))


def noisy_pose(rotation, translation, sigma, rng, translation_weight=1.0):
    angular = torch.randn(len(rotation), 3, device=rotation.device, generator=rng) * sigma
    linear = torch.randn(len(rotation), 3, device=rotation.device, generator=rng) * sigma / math.sqrt(translation_weight)
    return rotation @ exp(angular), translation + linear


def denoising_loss(model, rotation, translation, sdf, scale, rng, translation_weight=1.0,
                   sigma_max=2.5):
    sigma = folded_edm_sigma(len(rotation), rotation.device, rng, sigma_max)
    noisy_r, noisy_p = noisy_pose(rotation, translation, sigma, rng, translation_weight)
    pred_r, pred_p = model(noisy_r, noisy_p, sigma, sdf, scale)
    angular = log(pred_r.transpose(-1, -2) @ rotation)
    error = angular.square().sum(-1) + translation_weight * (pred_p - translation).square().sum(-1)
    sd = getattr(model, "module", model).sigma_data
    weight = (sigma.square() + sd * sd) / (sigma * sd).square()
    return (weight.flatten() * error).mean() / 6


def generator(model, sdf, scale, rng, sigma_init=2.5):
    """One denoiser call on a pose prior scaled by sigma_init."""
    batch = len(sdf)
    sigma = torch.full((batch, 1), sigma_init, device=sdf.device)
    initial_r = exp(sigma * torch.randn(batch, 3, device=sdf.device, generator=rng))
    initial_p = sigma * torch.randn(batch, 3, device=sdf.device, generator=rng)
    return model(initial_r, initial_p, sigma, sdf, scale)


def critic_residual(model, rotation, translation, folded_time, sdf, scale):
    """MGM critic: D(x, 0.002+u)-x, without time-dependent division."""
    pred_r, pred_p = model(rotation, translation, 0.002 + folded_time, sdf, scale)
    return torch.cat((log(rotation.transpose(-1, -2) @ pred_r), pred_p - translation), -1)

"""Conditional extension of the maintained hidden-flip R-MGM objective."""

from __future__ import annotations

import copy
import torch
from torch.nn.parallel import DistributedDataParallel

from .geometry import critic_orthant_jitter, mean_inner, path, target_sphere
from .networks import Critic, EDMCritic, EDMGenerator, Generator


class PromoterRMGM:
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        width = int(config.get("width", 256))
        blocks = int(config.get("blocks", 20))
        self.edm = config.get("generator_type", "standard") == "edm"
        self.generator = (EDMGenerator(width, blocks,
                                     float(config.get("edm_sigma_data", 0.5)),
                                     float(config.get("edm_sigma_init", 2.5)))
                          if self.edm else Generator(width, blocks)).to(device)
        self.critic = (EDMCritic(int(config.get("critic_width", width)), blocks,
                                 float(config.get("edm_sigma_data", 0.5)))
                       if self.edm else Critic(int(config.get("critic_width", width)), blocks)).to(device)
        self.ema = copy.deepcopy(self.generator).eval()
        self.opt_g = torch.optim.AdamW(self.generator.parameters(), lr=float(config.get("lr_g", 2e-4)), weight_decay=0)
        self.opt_c = torch.optim.AdamW(self.critic.parameters(), lr=float(config.get("lr_c", 2e-4)), weight_decay=0)
        self.iteration = 0
        self.generator_updates = 0
        self.critic_updates = 0
        self.generator_ddp = None
        self.critic_ddp = None

    def enable_ddp(self) -> None:
        device_ids = [self.device.index] if self.device.type == "cuda" else None
        self.generator_ddp = DistributedDataParallel(
            self.generator, device_ids=device_ids, broadcast_buffers=False,
            gradient_as_bucket_view=True)
        self.critic_ddp = DistributedDataParallel(
            self.critic, device_ids=device_ids, broadcast_buffers=False,
            gradient_as_bucket_view=True)

    @torch.no_grad()
    def initialize_from_denoiser(self, weights: dict[str, torch.Tensor]) -> None:
        """Transfer a conditional denoiser into a fresh generator and critic."""
        if self.edm:
            raise ValueError("Use initialize_from_edm for EDM checkpoints")
        generator = self.generator.net
        critic = self.critic.net
        if (generator.stem.out_channels != critic.stem.out_channels
                or len(generator.blocks) != len(critic.blocks)):
            raise ValueError("Denoiser initialization requires matching generator and critic backbones")

        self.generator.load_state_dict(weights)
        self.ema.load_state_dict(weights)
        critic.blocks.load_state_dict(generator.blocks.state_dict())
        # Both stems begin with four sequence channels and one CAGE channel.
        # The critic's additional time features initially contribute zero.
        critic.stem.weight.zero_()
        critic.stem.weight[:, :generator.stem.in_channels].copy_(generator.stem.weight)
        critic.stem.bias.copy_(generator.stem.bias)

    @torch.no_grad()
    def initialize_from_edm(self, weights: dict[str, torch.Tensor]) -> None:
        """Initialize both networks from one conditional, noise-aware denoiser."""
        if not self.edm or self.config.get("critic_width", self.config["width"]) != self.config["width"]:
            raise ValueError("EDM initialization requires matching EDM generator and critic widths")
        self.generator.load_state_dict(weights)
        self.ema.load_state_dict(weights)
        self.critic.denoiser.load_state_dict(weights)
        # Its projected D(x, t + 0.002) - x residual is subsequently trained
        # against the R-MGM path velocity.

    def observation(self, labels: torch.Tensor, signal: torch.Tensor, rng: torch.Generator,
                    critic_noise: bool = False):
        noise = torch.randn((*labels.shape, 4), device=self.device, generator=rng)
        generator = self.generator
        if self.generator_ddp is not None and torch.is_grad_enabled():
            generator = self.generator_ddp
        x0 = generator(noise, signal)
        target = target_sphere(labels).to(self.device)
        t = torch.rand((len(labels), 1, 1), device=self.device, generator=rng) * 0.5
        hidden = torch.randint(0, 2, (len(labels), 1, 1), device=self.device, generator=rng)
        s = t + hidden * (1.0 - 2.0 * t)
        x, velocity = path(x0, target, s)
        if critic_noise:
            x, velocity = critic_orthant_jitter(
                x, velocity, t, float(self.config.get("critic_noise_angle", 0.0)), rng)
        return t, x, velocity

    def update(self, labels: torch.Tensor, signal: torch.Tensor, rng: torch.Generator) -> dict:
        labels, signal = labels.to(self.device), signal.to(self.device)
        self.generator.train()
        self.critic.train()
        warmup = self.iteration < int(self.config.get("critic_warmup", 500))
        n_critic = 1 if warmup else int(self.config.get("critic_steps", 5))
        for _ in range(n_critic):
            with torch.no_grad():
                t, x, velocity = self.observation(labels, signal, rng, critic_noise=True)
            self.opt_c.zero_grad(set_to_none=True)
            critic = self.critic_ddp if self.critic_ddp is not None else self.critic
            residual = critic(t, x, signal) - velocity
            critic_loss = mean_inner(residual, residual)
            if not torch.isfinite(critic_loss):
                raise FloatingPointError(f"Non-finite critic loss at step {self.iteration}")
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.config.get("grad_clip", 1.0)))
            if not all(torch.isfinite(p.grad).all() for p in self.critic.parameters() if p.grad is not None):
                raise FloatingPointError(f"Non-finite critic gradient at step {self.iteration}")
            self.opt_c.step()
            self.critic_updates += 1

        result = {"critic_loss": float(critic_loss.detach()), "generator_updated": False}
        if not warmup:
            self.critic.requires_grad_(False)
            try:
                self.opt_g.zero_grad(set_to_none=True)
                t, x, velocity = self.observation(labels, signal, rng)
                field = self.critic(t, x, signal)
                # Frozen critic weights; gradients through its input reach the generator.
                generator_loss = 2 * mean_inner(field, velocity) - mean_inner(field, field)
                if not torch.isfinite(generator_loss):
                    raise FloatingPointError(f"Non-finite generator loss at step {self.iteration}")
                generator_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), float(self.config.get("grad_clip", 1.0)))
                if not all(torch.isfinite(p.grad).all() for p in self.generator.parameters() if p.grad is not None):
                    raise FloatingPointError(f"Non-finite generator gradient at step {self.iteration}")
                self.opt_g.step()
            finally:
                self.critic.requires_grad_(True)
            decay = float(self.config.get("ema_decay", 0.999))
            with torch.no_grad():
                for avg, live in zip(self.ema.parameters(), self.generator.parameters()):
                    avg.lerp_(live, 1.0 - decay)
            self.generator_updates += 1
            result.update(generator_loss=float(generator_loss.detach()), generator_updated=True)
        self.iteration += 1
        if self.generator_ddp is not None:
            keys = [key for key in ("critic_loss", "generator_loss") if key in result]
            losses = torch.tensor([result[key] for key in keys], device=self.device)
            torch.distributed.all_reduce(losses)
            result.update(zip(keys, (losses / torch.distributed.get_world_size()).tolist()))
        return result

    @torch.no_grad()
    def sample(self, signal: torch.Tensor, rng: torch.Generator, use_ema: bool = True) -> torch.Tensor:
        model = self.ema if use_ema else self.generator
        model.eval()
        signal = signal.to(self.device)
        noise = torch.randn((*signal.shape[:2], 4), device=self.device, generator=rng)
        return model(noise, signal)

    def state_dict(self) -> dict:
        return {"generator": self.generator.state_dict(), "critic": self.critic.state_dict(),
                "ema": self.ema.state_dict(), "opt_g": self.opt_g.state_dict(),
                "opt_c": self.opt_c.state_dict(), "iteration": self.iteration,
                "generator_updates": self.generator_updates, "critic_updates": self.critic_updates,
                "config": self.config}

    def load_state_dict(self, state: dict) -> None:
        self.generator.load_state_dict(state["generator"])
        self.critic.load_state_dict(state["critic"])
        self.ema.load_state_dict(state["ema"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_c.load_state_dict(state["opt_c"])
        self.iteration = state["iteration"]
        self.generator_updates = state["generator_updates"]
        self.critic_updates = state["critic_updates"]

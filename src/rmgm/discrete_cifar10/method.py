"""R-MGM updates and warmup checkpoint transfer."""

import copy

import torch
from torch.nn.parallel import DistributedDataParallel

from .geometry import inner, path, target
from .networks import Critic, Generator


class RMGM:
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        kw = {k: config[k] for k in ("base", "dropout", "sigma_data", "sigma_init")}
        self.generator = Generator(**kw).to(device)
        self.critic = Critic(**kw).to(device)
        self.ema = copy.deepcopy(self.generator).eval()
        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=config["lr_g"])
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=config["lr_c"])
        self.step = 0
        self.generator_ddp = None
        self.critic_ddp = None

    def enable_ddp(self):
        """Synchronize trainable networks; optimizers still own the base modules."""
        index = self.device.index if self.device.type == "cuda" else None
        ids = [index] if index is not None else None
        self.generator_ddp = DistributedDataParallel(self.generator, device_ids=ids,
                                                      broadcast_buffers=False)
        self.critic_ddp = DistributedDataParallel(self.critic, device_ids=ids,
                                                   broadcast_buffers=False)

    def initialize_from_denoiser(self, weights: dict):
        self.generator.load_state_dict(weights)
        self.ema.load_state_dict(weights)
        self.critic.denoiser.load_state_dict(weights)

    def _observation(self, labels: torch.Tensor, detach: bool):
        noise = torch.randn((len(labels), 3, 32, 32), device=self.device)
        generator = (self.generator_ddp if self.generator_ddp is not None
                     and torch.is_grad_enabled() else self.generator)
        generated = generator(noise)
        real = target(labels)
        t = torch.rand((len(labels), 1, 1, 1, 1), device=self.device) * 0.5
        flip = torch.randint(0, 2, t.shape, device=self.device)
        s = t + flip * (1 - 2 * t)
        point, velocity = path(generated, real, s)
        return t, (point.detach() if detach else point), velocity.detach() if detach else velocity

    def update(self, labels: torch.Tensor) -> dict:
        labels = labels.to(self.device)
        self.generator.train()
        self.critic.train()
        critic_only = self.step < self.config["critic_warmup"]
        for _ in range(1 if critic_only else self.config["critic_steps"]):
            with torch.no_grad():
                t, x, velocity = self._observation(labels, True)
            self.opt_c.zero_grad(set_to_none=True)
            critic = self.critic_ddp if self.critic_ddp is not None else self.critic
            error = critic(t, x) - velocity
            loss_c = inner(error, error)
            if not torch.isfinite(loss_c):
                raise FloatingPointError("Nonfinite critic loss")
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config["grad_clip"])
            self.opt_c.step()
        result = {"critic_loss": float(loss_c.detach())}
        if not critic_only:
            self.critic.requires_grad_(False)
            try:
                self.opt_g.zero_grad(set_to_none=True)
                t, x, velocity = self._observation(labels, False)
                field = self.critic(t, x)
                loss_g = 2 * inner(field, velocity) - inner(field, field)
                if not torch.isfinite(loss_g):
                    raise FloatingPointError("Nonfinite generator loss")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.config["grad_clip"])
                self.opt_g.step()
            finally:
                self.critic.requires_grad_(True)
            with torch.no_grad():
                for avg, live in zip(self.ema.parameters(), self.generator.parameters()):
                    avg.lerp_(live, 1 - self.config["ema_decay"])
            result["generator_loss"] = float(loss_g.detach())
        self.step += 1
        return result

    def state_dict(self) -> dict:
        return {"generator": self.generator.state_dict(), "critic": self.critic.state_dict(),
                "ema": self.ema.state_dict(), "opt_g": self.opt_g.state_dict(),
                "opt_c": self.opt_c.state_dict(), "step": self.step, "config": self.config}

    def load_state_dict(self, state: dict):
        if state["config"] != self.config:
            raise ValueError("Checkpoint configuration mismatch")
        for name in ("generator", "critic", "ema"):
            getattr(self, name).load_state_dict(state[name])
        for name in ("opt_g", "opt_c"):
            getattr(self, name).load_state_dict(state[name])
        self.step = state["step"]

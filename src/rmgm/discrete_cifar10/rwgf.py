"""Matched R-WGF-Sinkhorn teacher for the shared discrete generator."""

import copy

import torch
from torch.nn import functional as F

from .geometry import expected_rgb, normalize_positive, target, tangent
from .networks import Generator


def sinkhorn(cost: torch.Tensor, epsilon: float, iterations: int) -> torch.Tensor:
    """Balanced entropic plan; detached teacher weights use FP64."""
    cost = cost.double()
    log_k = -cost / epsilon
    n, m = cost.shape
    a = torch.full((n,), -torch.log(torch.tensor(float(n), device=cost.device)), device=cost.device)
    b = torch.full((m,), -torch.log(torch.tensor(float(m), device=cost.device)), device=cost.device)
    u = torch.zeros_like(a)
    v = torch.zeros_like(b)
    for _ in range(iterations):
        u = a - torch.logsumexp(log_k + v[None], dim=1)
        v = b - torch.logsumexp(log_k + u[:, None], dim=0)
    return (log_k + u[:, None] + v[None]).exp().float().detach()


def feature(x: torch.Tensor, kind: str, encoder=None) -> torch.Tensor:
    if kind == "hellinger":
        return x.flatten(1) / (x.shape[1] * x.shape[3] * x.shape[4]) ** 0.5
    rgb = expected_rgb(x)
    if kind == "rgb":
        rms = rgb.square().mean((2, 3), keepdim=True).sqrt().expand_as(rgb)
        return torch.cat((rgb, rms), 1).flatten(1) / rgb[0].numel() ** 0.5
    if kind == "dino":
        if encoder is None:
            raise ValueError("DINO feature requested without a local encoder")
        upsampled = F.interpolate((rgb + 1) / 2, (224, 224), mode="bicubic", align_corners=False)
        output = encoder(upsampled)
        if isinstance(output, (tuple, list)):
            output = torch.cat([value.flatten(1) for value in output], 1)
        return output.flatten(1)
    raise ValueError(kind)


class RWGF:
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        kw = {k: config[k] for k in ("base", "dropout", "sigma_data", "sigma_init")}
        self.generator = Generator(**kw).to(device)
        self.ema = copy.deepcopy(self.generator).eval()
        self.optimizer = torch.optim.Adam(self.generator.parameters(), lr=config["rwgf_lr"])
        self.step = 0
        self.encoder = None
        if config.get("dino_torchscript"):
            self.encoder = torch.jit.load(config["dino_torchscript"], map_location=device).eval()
            self.encoder.requires_grad_(False)

    def update(self, labels: torch.Tensor) -> dict:
        labels = labels.to(self.device)
        b = len(labels)
        x = self.generator(torch.randn((b, 3, 32, 32), device=self.device))
        with torch.no_grad():
            other = self.generator(torch.randn((b, 3, 32, 32), device=self.device))
            real = target(labels)
        loss = 0
        diagnostics = {}
        for name in self.config["rwgf_features"]:
            live = feature(x, name, self.encoder)
            positive = feature(real, name, self.encoder).detach()
            negative = feature(other, name, self.encoder).detach()
            with torch.no_grad():
                cost_pos = torch.cdist(live.detach().float(), positive.float()).square() / 2
                cost_neg = torch.cdist(live.detach().float(), negative.float()).square() / 2
                scale = cost_pos.mean().clamp_min(1e-8)
                wp = sinkhorn(cost_pos / scale, self.config["sinkhorn_epsilon"],
                              self.config["sinkhorn_iterations"]) * b
                wn = sinkhorn(cost_neg / scale, self.config["sinkhorn_epsilon"],
                              self.config["sinkhorn_iterations"]) * b
            # Differentiating this potential gives a covector in square-root coordinates.
            potential = ((torch.cdist(live.float(), positive.float()).square() / 2 * wp).sum()
                         - (torch.cdist(live.float(), negative.float()).square() / 2 * wn).sum()) / (b * scale)
            covector = torch.autograd.grad(potential, x, retain_graph=True)[0]
            velocity = tangent(x, -covector)
            rms = velocity.square().sum(2).mean().sqrt().clamp_min(1e-8)
            teacher = normalize_positive(x.detach() + self.config["rwgf_eta"] * velocity.detach() / rms)
            loss = loss + (x - teacher).square().sum(2).mean() / len(self.config["rwgf_features"])
            diagnostics[f"rms_{name}"] = float(rms.detach())
        self.optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite R-WGF loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.config["grad_clip"])
        self.optimizer.step()
        with torch.no_grad():
            for avg, live in zip(self.ema.parameters(), self.generator.parameters()):
                avg.lerp_(live, 1 - self.config["ema_decay"])
        self.step += 1
        return {"loss": float(loss.detach()), **diagnostics}

    def state_dict(self):
        return {"generator": self.generator.state_dict(), "ema": self.ema.state_dict(),
                "optimizer": self.optimizer.state_dict(), "step": self.step, "config": self.config}

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("Checkpoint configuration mismatch")
        self.generator.load_state_dict(state["generator"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]

"""Train a conditional promoter denoiser for model initialization."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rmgm.dna.data import PromoterArrays
from rmgm.dna.geometry import sphere_exp, tangent, target_sphere
from rmgm.dna.networks import Generator

VALID_NOISE_FRACTIONS = (0.25, 0.75, 1.0)


def gaussian_corruption(clean: torch.Tensor, noise_fraction: torch.Tensor | float,
                        rng: torch.Generator) -> torch.Tensor:
    """Interpolate from clean inputs to the generator's standard Gaussian prior."""
    fraction = torch.as_tensor(noise_fraction, device=clean.device, dtype=clean.dtype)
    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=rng)
    return (1 - fraction).sqrt() * clean + fraction.sqrt() * noise


def reconstruction_error(prediction: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    return (prediction - clean).square().sum(dim=-1).mean()


@torch.no_grad()
def validate_denoiser(generator: Generator, loader: DataLoader, device: torch.device,
                      seed: int) -> dict[str, float]:
    """Reuse the same validation examples and noise draws at every checkpoint."""
    generator.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    totals = dict.fromkeys(VALID_NOISE_FRACTIONS, 0.0)
    examples = 0
    for labels, signal in loader:
        clean = target_sphere(labels.to(device))
        signal = signal.to(device)
        for fraction in VALID_NOISE_FRACTIONS:
            corrupted = gaussian_corruption(clean, fraction, rng)
            error = reconstruction_error(generator(corrupted, signal), clean)
            if not torch.isfinite(error):
                raise FloatingPointError("Non-finite denoiser validation loss")
            totals[fraction] += float(error) * len(labels)
        examples += len(labels)
    generator.train()
    if not examples:
        raise ValueError("Denoiser validation requires at least one example")
    return {str(fraction): total / examples for fraction, total in totals.items()}


def warmup_step(generator: Generator, optimizer: torch.optim.Optimizer,
                labels: torch.Tensor, signal: torch.Tensor,
                rng: torch.Generator, grad_clip: float, gaussian: bool = False) -> float:
    """Reconstruct clean square-root probabilities from corrupted inputs."""
    clean = target_sphere(labels)
    if gaussian:
        # Use pure prior draws for 10% of examples to train the exact sampling input.
        fraction = torch.rand((len(labels), 1, 1), device=clean.device, generator=rng)
        fraction = torch.where(fraction >= 0.9, 1.0, fraction)
        corrupted = gaussian_corruption(clean, fraction, rng)
    else:
        displacement = tangent(clean, torch.randn(clean.shape, device=clean.device, generator=rng))
        displacement = displacement / displacement.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        angle = 0.1 + 1.4 * torch.rand((len(labels), 1, 1), device=clean.device, generator=rng)
        corrupted = sphere_exp(clean, displacement * angle)
    predicted = generator(corrupted, signal)
    # Chordal squared distance is smooth at exact matches on the sphere.
    loss = reconstruction_error(predicted, clean)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite generator warmup loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
    if not all(torch.isfinite(p.grad).all() for p in generator.parameters() if p.grad is not None):
        raise FloatingPointError("Non-finite generator warmup gradient")
    optimizer.step()
    return float(loss.detach())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("spherical", "gaussian"), default="spherical")
    parser.add_argument("--valid-examples", type=int, default=512)
    args = parser.parse_args()
    if args.steps < 1 or args.valid_examples < 1:
        parser.error("--steps and --valid-examples must be positive")
    config = json.loads(args.config.read_text())
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    rng = torch.Generator(device=device).manual_seed(seed + 3000)
    generator = Generator(int(config["width"]), int(config["blocks"])).to(device)
    optimizer = torch.optim.AdamW(generator.parameters(), lr=float(config["lr_g"]), weight_decay=0)
    dataset = PromoterArrays(args.data, "train", int(config["train_shift"]), seed)
    batch_size = int(config["batch_size"])
    if len(dataset) < batch_size:
        raise ValueError("Warmup requires at least one full training batch")
    gaussian = args.mode == "gaussian"
    if gaussian:
        valid = PromoterArrays(args.data, "valid", 0, seed)
        valid = torch.utils.data.Subset(valid, range(min(len(valid), args.valid_examples)))
        valid_loader = DataLoader(valid, batch_size=batch_size,
                                  generator=torch.Generator().manual_seed(seed + 4001))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps({"config": config, "steps": args.steps,
        "corruption": args.mode, "loss": "mean squared chordal distance",
        "validation_noise_fractions": VALID_NOISE_FRACTIONS if gaussian else None,
        "validation_examples": len(valid) if gaussian else None,
        "code_commit": os.environ.get("RMGM_GIT_COMMIT")}, indent=2) + "\n")
    started = time.monotonic()
    step = 0
    epoch = 0
    with (args.output / "history.jsonl").open("w") as history:
        def log(event: dict) -> None:
            history.write(json.dumps(event) + "\n")
            history.flush()
            print(event, flush=True)

        if gaussian:
            log({"step": 0, "split": "valid", "loss_by_noise_fraction":
                 validate_denoiser(generator, valid_loader, device, seed + 4000)})
        while step < args.steps:
            dataset.set_epoch(epoch)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                drop_last=True, num_workers=int(config.get("num_workers", 0)))
            for labels, signal in loader:
                loss = warmup_step(generator, optimizer, labels.to(device), signal.to(device),
                                   rng, float(config["grad_clip"]), gaussian=gaussian)
                step += 1
                if step % 50 == 0 or step == args.steps:
                    event = {"phase": "generator_warmup", "step": step,
                             "seconds": time.monotonic() - started, "loss": loss}
                    log(event)
                if gaussian and step in (1000, args.steps):
                    log({"step": step, "split": "valid", "loss_by_noise_fraction":
                         validate_denoiser(generator, valid_loader, device, seed + 4000)})
                    checkpoint = args.output / f"denoiser_{step}.pt"
                    staging = checkpoint.with_suffix(".tmp")
                    torch.save({"generator": generator.state_dict(), "config": config,
                                "steps": step, "corruption": args.mode}, staging)
                    os.replace(staging, checkpoint)
                    print(f"Saved {checkpoint}", flush=True)
                if step == args.steps:
                    break
            epoch += 1
    if not gaussian:
        checkpoint = args.output / "generator_warmup.pt"
        torch.save({"generator": generator.state_dict(), "config": config, "steps": step}, checkpoint)
        print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()

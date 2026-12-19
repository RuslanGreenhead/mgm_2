"""Train a conditional promoter denoiser for model initialization."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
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


def warmup_step(generator: torch.nn.Module, optimizer: torch.optim.Optimizer,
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
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-weights", type=Path, help="Load weights and start a fresh optimizer")
    initialization.add_argument("--resume", type=Path, help="Restore optimizer and random streams")
    args = parser.parse_args()
    if args.steps < 1 or args.valid_examples < 1:
        parser.error("--steps and --valid-examples must be positive")
    if (args.init_weights or args.resume) and args.mode != "gaussian":
        parser.error("Checkpoint initialization requires --mode gaussian")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if world_size == 1:
        run(args, device, 0, 1)
        return
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        parser.error("Distributed denoising supports CUDA and CPU")
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, dist.get_rank(), world_size)
    finally:
        dist.destroy_process_group()


def run(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    config = json.loads(args.config.read_text())
    primary = rank == 0
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 3000 + rank)
    generator = Generator(int(config["width"]), int(config["blocks"])).to(device)
    optimizer = torch.optim.AdamW(generator.parameters(), lr=float(config["lr_g"]), weight_decay=0)
    dataset = PromoterArrays(args.data, "train", int(config["train_shift"]), seed)
    batch_size = int(config["batch_size"])
    if batch_size < 1 or batch_size % world_size:
        raise ValueError("Global batch size must be positive and divisible by the rank count")
    local_batch = batch_size // world_size
    if len(dataset) < batch_size:
        raise ValueError("Warmup requires at least one full training batch")
    gaussian = args.mode == "gaussian"
    if gaussian and primary:
        valid = PromoterArrays(args.data, "valid", 0, seed)
        valid = torch.utils.data.Subset(valid, range(min(len(valid), args.valid_examples)))
        valid_loader = DataLoader(valid, batch_size=batch_size,
                                  generator=torch.Generator().manual_seed(seed + 4001))
    step = 0
    source = args.init_weights or args.resume
    initial_checkpoint = str(args.init_weights.resolve()) if args.init_weights else None
    if source:
        if args.init_weights and args.output.resolve() == source.resolve().parent:
            raise ValueError("Use a separate output directory for weight initialization")
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["corruption"] != args.mode or state["config"] != config:
            raise ValueError("Checkpoint corruption and configuration must match")
        generator.load_state_dict(state["generator"])
        step = int(state["steps"])
        if args.steps <= step:
            raise ValueError("--steps is a total target and must exceed the checkpoint step")
        if args.resume:
            if len(state.get("rank_rng", [])) != world_size:
                raise ValueError("Resume requires a full checkpoint and the original rank count")
            optimizer.load_state_dict(state["optimizer"])
            rng.set_state(state["rank_rng"][rank])
            initial_checkpoint = state.get("initial_checkpoint")

    training_model = generator
    if world_size > 1:
        ids = [device.index] if device.type == "cuda" else None
        training_model = DistributedDataParallel(generator, device_ids=ids, broadcast_buffers=False,
                                                 gradient_as_bucket_view=True)

    if primary:
        args.output.mkdir(parents=True, exist_ok=True)
        if gaussian and not args.resume and (args.output / "history.jsonl").exists():
            raise FileExistsError("A fresh denoising run requires a fresh output directory")
        metadata = {"config": config, "steps": args.steps, "start_step": step,
                    "corruption": args.mode, "loss": "mean squared chordal distance",
                    "validation_noise_fractions": VALID_NOISE_FRACTIONS if gaussian else None,
                    "validation_examples": len(valid) if gaussian else None,
                    "world_size": world_size, "batch_size_per_rank": local_batch,
                    "checkpoint_source": str(source.resolve()) if source else None,
                    "initial_checkpoint": initial_checkpoint,
                    "optimizer_restored": bool(args.resume),
                    "code_commit": os.environ.get("RMGM_GIT_COMMIT")}
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    history_file = ((args.output / "history.jsonl").open("a" if args.resume else "w")
                    if primary else nullcontext())
    started = time.monotonic()
    batches_per_epoch = len(dataset) // batch_size
    epoch, skip_batches = divmod(step, batches_per_epoch)
    batch_slice = slice(rank * local_batch, (rank + 1) * local_batch)
    with history_file as history:
        def log(event: dict) -> None:
            history.write(json.dumps(event) + "\n")
            history.flush()
            print(event, flush=True)

        if gaussian and primary and not args.resume:
            log({"step": step, "split": "valid", "loss_by_noise_fraction":
                 validate_denoiser(generator, valid_loader, device, seed + 4000)})
        while step < args.steps:
            dataset.set_epoch(epoch)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                drop_last=True, num_workers=int(config.get("num_workers", 0)),
                                generator=torch.Generator().manual_seed(seed + epoch))
            for batch_index, (labels, signal) in enumerate(loader):
                if batch_index < skip_batches:
                    continue
                loss = warmup_step(training_model, optimizer, labels[batch_slice].to(device),
                                   signal[batch_slice].to(device),
                                   rng, float(config["grad_clip"]), gaussian=gaussian)
                step += 1
                if step % 50 == 0 or step == args.steps:
                    if world_size > 1:
                        average = torch.tensor(loss, device=device)
                        dist.all_reduce(average)
                        loss = float(average) / world_size
                    if primary:
                        log({"phase": "generator_warmup", "step": step,
                             "seconds": time.monotonic() - started, "loss": loss})
                milestone = step in (1000, 5000, 20000, 50000, 100000, args.steps)
                if gaussian and (milestone or step % 1000 == 0):
                    rank_rng = [rng.get_state()] if world_size == 1 else None
                    if world_size > 1:
                        rank_rng = [None] * world_size if primary else None
                        dist.gather_object(rng.get_state(), rank_rng, dst=0)
                    if primary:
                        if milestone:
                            log({"step": step, "split": "valid", "loss_by_noise_fraction":
                                 validate_denoiser(generator, valid_loader, device, seed + 4000)})
                        checkpoint = args.output / "last.pt"
                        staging = checkpoint.with_suffix(".tmp")
                        torch.save({"generator": generator.state_dict(), "config": config,
                                    "steps": step, "corruption": args.mode,
                                    "optimizer": optimizer.state_dict(), "rank_rng": rank_rng,
                                    "initial_checkpoint": initial_checkpoint}, staging)
                        if milestone:
                            os.link(staging, args.output / f"denoiser_{step}.pt")
                        os.replace(staging, checkpoint)
                        print(f"Saved step {step} to {checkpoint.parent}", flush=True)
                if step == args.steps:
                    break
            epoch += 1
            skip_batches = 0
    if not gaussian and primary:
        checkpoint = args.output / "generator_warmup.pt"
        torch.save({"generator": generator.state_dict(), "config": config, "steps": step}, checkpoint)
        print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()

"""EDM-style conditional denoising warmup for the DNA R-MGM generator."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from rmgm.dna.data import PromoterArrays
from rmgm.dna.geometry import target_sphere
from rmgm.dna.networks import EDMGenerator


VALID_SIGMAS = (0.1, 1.0, 2.5)
MILESTONES = (5000, 20000, 50000)


def sample_sigmas(count: int, maximum: float, device: torch.device,
                  rng: torch.Generator) -> torch.Tensor:
    """MGM's reflected EDM log-normal distribution, capped at maximum."""
    log_sigma = -1.2 + 1.2 * torch.randn(count, 1, 1, device=device, generator=rng)
    bound = torch.log(torch.tensor(maximum, device=device))
    return torch.where(log_sigma > bound, 2 * bound - log_sigma, log_sigma).exp()


def edm_loss(model: torch.nn.Module, clean: torch.Tensor, signal: torch.Tensor,
             sigma: torch.Tensor, sigma_data: float, rng: torch.Generator) -> torch.Tensor:
    noisy = clean + sigma * torch.randn(clean.shape, device=clean.device, generator=rng)
    prediction = model(noisy, signal, sigma)
    sd = sigma_data
    weight = (sigma.square() + sd ** 2) / (sigma * sd).square()
    return (weight * (prediction - clean).square()).sum(dim=-1).mean()


@torch.no_grad()
def validate(model: EDMGenerator, loader: DataLoader, device: torch.device,
             seed: int) -> dict[str, float]:
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    totals = {str(sigma): 0.0 for sigma in VALID_SIGMAS}
    examples = 0
    for labels, signal in loader:
        clean, signal = target_sphere(labels.to(device)), signal.to(device)
        for sigma in VALID_SIGMAS:
            noisy = clean + sigma * torch.randn(clean.shape, device=device, generator=rng)
            error = (model.denoise(noisy, sigma, signal) - clean).square().sum(-1).mean()
            totals[str(sigma)] += float(error) * len(labels)
        examples += len(labels)
    model.train()
    return {key: value / examples for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total target steps")
    parser.add_argument("--valid-examples", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.valid_examples < 1:
        parser.error("steps and valid-examples must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if world_size > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        elif device.type != "cpu":
            parser.error("Distributed warmup supports CUDA and CPU")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, dist.get_rank() if world_size > 1 else 0, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def run(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:

    config = json.loads(args.config.read_text())
    if config.get("generator_type") != "edm":
        parser.error("EDM warmup requires generator_type=edm")
    primary = rank == 0
    seed = int(config["seed"])
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 3000 + rank)
    model = EDMGenerator(int(config["width"]), int(config["blocks"]),
                         float(config["edm_sigma_data"]),
                         float(config["edm_sigma_init"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr_g"]), weight_decay=0)
    train = PromoterArrays(args.data, "train", int(config["train_shift"]), seed)
    if primary:
        valid_data = PromoterArrays(args.data, "valid", 0, seed)
        valid = Subset(valid_data, range(min(len(valid_data), args.valid_examples)))
        valid_loader = DataLoader(valid, batch_size=int(config["batch_size"]))
    batch_size = int(config["batch_size"])
    if batch_size % world_size:
        raise ValueError("Global batch must be divisible by DDP rank count")
    local_batch = batch_size // world_size
    batches_per_epoch = len(train) // batch_size
    if batches_per_epoch < 1:
        raise ValueError("Training set is smaller than one batch")

    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["corruption"] != "edm" or state["config"] != config:
            raise ValueError("EDM resume checkpoint and configuration do not match")
        model.load_state_dict(state["generator"])
        optimizer.load_state_dict(state["optimizer"])
        rank_rng = state.get("rank_rng", [state.get("rng")])
        if len(rank_rng) != world_size:
            raise ValueError("Resume requires the original DDP rank count")
        rng.set_state(rank_rng[rank])
        step = int(state["steps"])
    if args.steps <= step:
        raise ValueError("steps must exceed the checkpoint step")
    training_model = model
    if world_size > 1:
        training_model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False, gradient_as_bucket_view=True)
    if primary:
        args.output.mkdir(parents=True, exist_ok=True)
        if not args.resume and (args.output / "history.jsonl").exists():
            raise FileExistsError("Use a new directory for a fresh EDM warmup")
        (args.output / "run.json").write_text(json.dumps({
            "config": config, "steps": args.steps, "start_step": step,
            "corruption": "edm", "sigma_distribution": "reflected_log_normal",
            "validation_sigmas": VALID_SIGMAS, "validation_examples": len(valid),
            "world_size": world_size, "batch_size_per_rank": local_batch,
            "checkpoint_source": str(args.resume) if args.resume else None,
            "code_commit": os.environ.get("RMGM_GIT_COMMIT")}, indent=2) + "\n")

    started = time.monotonic()
    epoch, skip = divmod(step, batches_per_epoch)
    history_file = ((args.output / "history.jsonl").open("a" if args.resume else "w")
                    if primary else nullcontext())
    with history_file as history:
        def log(event: dict) -> None:
            history.write(json.dumps(event) + "\n")
            history.flush()
            print(event, flush=True)

        if not args.resume and primary:
            log({"step": 0, "split": "valid", "loss_by_sigma":
                 validate(model, valid_loader, device, seed + 4000)})
        if world_size > 1:
            dist.barrier()
        while step < args.steps:
            train.set_epoch(epoch)
            loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True,
                                num_workers=int(config.get("num_workers", 0)),
                                generator=torch.Generator().manual_seed(seed + epoch))
            for batch_index, (labels, signal) in enumerate(loader):
                if batch_index < skip:
                    continue
                batch_slice = slice(rank * local_batch, (rank + 1) * local_batch)
                clean = target_sphere(labels[batch_slice].to(device))
                signal = signal[batch_slice].to(device)
                sigma = sample_sigmas(len(clean), model.sigma_init, device, rng)
                loss = edm_loss(training_model, clean, signal, sigma, model.sigma_data, rng)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite EDM loss at step {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
                optimizer.step()
                step += 1
                if step % 50 == 0 or step == args.steps:
                    value = loss.detach()
                    if world_size > 1:
                        dist.all_reduce(value)
                        value /= world_size
                    if primary:
                        log({"phase": "edm_warmup", "step": step,
                             "seconds": time.monotonic() - started, "loss": float(value)})
                if step in MILESTONES or step == args.steps or step % 1000 == 0:
                    rank_rng = [rng.get_state()] if world_size == 1 else None
                    if world_size > 1:
                        rank_rng = [None] * world_size if primary else None
                        dist.gather_object(rng.get_state(), rank_rng, dst=0)
                    if primary and (step in MILESTONES or step == args.steps):
                        log({"step": step, "split": "valid", "loss_by_sigma":
                             validate(model, valid_loader, device, seed + 4000)})
                    if primary:
                        checkpoint = {"generator": model.state_dict(), "config": config,
                                  "steps": step, "corruption": "edm",
                                  "edm_sigma_data": model.sigma_data,
                                  "edm_sigma_init": model.sigma_init,
                                  "optimizer": optimizer.state_dict(),
                                  "rank_rng": rank_rng}
                        staging = args.output / "last.pt.tmp"
                        torch.save(checkpoint, staging)
                        if step in MILESTONES or step == args.steps:
                            milestone = args.output / f"denoiser_{step}.pt"
                            if not milestone.exists():
                                os.link(staging, milestone)
                        os.replace(staging, args.output / "last.pt")
                    if world_size > 1:
                        dist.barrier()
                if step == args.steps:
                    break
            epoch += 1
            skip = 0


if __name__ == "__main__":
    main()

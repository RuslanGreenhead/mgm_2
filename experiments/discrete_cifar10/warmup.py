"""First HPC stage: resumable EDM-style denoising of CIFAR-10 RGB bytes."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from rmgm.discrete_cifar10.networks import Generator, logistic_probabilities
from experiments.discrete_cifar10.common import (batch, data_split, load_config,
                                                  restore_rng, rng_state, save)


def sample_sigma(count: int, maximum: float, device: torch.device):
    log_sigma = -1.2 + 1.2 * torch.randn(count, device=device)
    bound = math.log(maximum)
    return torch.where(log_sigma > bound, 2 * bound - log_sigma, log_sigma).exp()


def warmup_loss(model: Generator, labels: torch.Tensor, config: dict):
    clean = labels.float() / 127.5 - 1
    sigma = sample_sigma(len(labels), config["sigma_init"], labels.device)[:, None, None, None]
    noisy = clean + sigma * torch.randn_like(clean)
    predicted, scale, _ = model(noisy, sigma)
    weight = (sigma.square() + config["sigma_data"] ** 2) / (sigma * config["sigma_data"]).square()
    edm = (weight * (predicted - clean).square()).mean()
    # The categorical term also trains the logistic scale, which EDM MSE cannot see.
    probability = logistic_probabilities(predicted, scale)
    categorical = -probability.gather(2, labels.long().unsqueeze(2)).clamp_min(1e-12).log().mean()
    return edm + config["categorical_weight"] * categorical


@torch.no_grad()
def validate(model, images, config, device):
    model.eval()
    labels = images[:min(64, len(images))].to(device)
    clean = labels.float() / 127.5 - 1
    result = {}
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(config["seed"] + 4000)
        for sigma in (0.1, 1.0, config["sigma_init"]):
            noisy = clean + sigma * torch.randn_like(clean)
            mean, _, _ = model.denoise(noisy, sigma)
            result[str(sigma)] = float(F.mse_loss(mean, clean))
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by DDP world size")
    device = torch.device(args.device)
    if world > 1:
        if device.type not in {"cuda", "cpu"}:
            raise ValueError("Multi-process warmup requires CUDA or CPU")
        backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group(backend)
    torch.manual_seed(config["seed"] + rank)
    train, valid = data_split(args.archive, config["valid_size"], config["seed"])
    model = Generator(config["base"], config["dropout"], config["sigma_data"],
                      config["sigma_init"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["warmup_lr"])
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Warmup configuration mismatch")
        model.load_state_dict(state["denoiser"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        saved_rng = state["rng"]
        if isinstance(saved_rng, list):
            if len(saved_rng) != world:
                raise ValueError("Resume requires the original DDP world size")
            restore_rng(saved_rng[rank])
        elif world == 1:
            restore_rng(saved_rng)
        else:
            raise ValueError("Single-process checkpoint cannot resume as DDP")
    training_model = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                      broadcast_buffers=False) if world > 1 else model)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    history = ((args.out / "history.jsonl").open("a" if args.resume else "w")
               if rank == 0 else None)
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        while step < args.steps:
            labels = batch(train, config["batch_size"] // world, device)
            optimizer.zero_grad(set_to_none=True)
            loss = warmup_loss(training_model, labels, config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite warmup loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            step += 1
            if step % config["log_every"] == 0 or step == args.steps:
                logged = loss.detach().clone()
                if world > 1:
                    dist.all_reduce(logged)
                    logged /= world
                peak_gib = (torch.cuda.max_memory_allocated(device) / 2**30
                            if device.type == "cuda" else 0.0)
                peak = torch.tensor(peak_gib, device=device)
                if world > 1:
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                record = {"step": step, "images_presented": step * config["batch_size"],
                          "loss": float(logged), "elapsed_seconds": time.monotonic() - started,
                          "peak_gpu_gib": float(peak)}
                if rank == 0:
                    history.write(json.dumps(record) + "\n")
                    history.flush()
                    print(record, flush=True)
            if step % config["checkpoint_every"] == 0 or step == args.steps:
                states = [None] * world if rank == 0 else None
                if world > 1:
                    dist.gather_object(rng_state(), states, dst=0)
                else:
                    states = [rng_state()]
                if rank == 0:
                    metrics = validate(model, valid, config, device)
                    state = {"denoiser": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "step": step, "config": config, "rng": states, "valid": metrics,
                             "world_size": world}
                    save(args.out / "last.pt", state)
                    save(args.out / f"denoiser_{step:07d}.pt", state)
                if world > 1:
                    dist.barrier()
    finally:
        if history is not None:
            history.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Train discrete R-MGM or the matched R-WGF-Sinkhorn generator."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from rmgm.discrete_cifar10.method import RMGM
from rmgm.discrete_cifar10.rwgf import RWGF
from experiments.discrete_cifar10.common import (batch, data_split, load_config,
                                                  restore_rng, rng_state, save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("rmgm", "rwgf"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--denoiser-init", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.resume and args.denoiser_init:
        parser.error("resume and denoiser-init are mutually exclusive")
    config = load_config(args.config)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must divide DDP world size")
    if world > 1 and args.method != "rmgm":
        raise ValueError("DDP is currently supported for R-MGM only")
    device = torch.device(args.device)
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(config["seed"] + rank)
    train, _ = data_split(args.archive, config["valid_size"], config["seed"])
    model = RMGM(config, device) if args.method == "rmgm" else RWGF(config, device)
    if args.denoiser_init:
        state = torch.load(args.denoiser_init, map_location="cpu", weights_only=True)
        if any(state["config"][k] != config[k] for k in
               ("base", "dropout", "sigma_data", "sigma_init")):
            raise ValueError("Denoiser architecture mismatch")
        if args.method == "rmgm":
            model.initialize_from_denoiser(state["denoiser"])
        else:
            model.generator.load_state_dict(state["denoiser"])
            model.ema.load_state_dict(state["denoiser"])
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["method"] != args.method:
            raise ValueError("Checkpoint method mismatch")
        model.load_state_dict(state["model"])
        saved_rng = state["rng"]
        if isinstance(saved_rng, list):
            if len(saved_rng) != world:
                raise ValueError("Resume requires the original DDP rank count")
            restore_rng(saved_rng[rank])
        elif world == 1:
            restore_rng(saved_rng)
        else:
            raise ValueError("Single-process checkpoint cannot resume as DDP")
    if world > 1:
        model.enable_ddp()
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
        while model.step < args.steps:
            values = model.update(batch(train, config["batch_size"] // world, device))
            step = model.step
            if step % config["log_every"] == 0 or step == args.steps:
                if world > 1:
                    keys = sorted(values)
                    reduced = torch.tensor([values[key] for key in keys], device=device)
                    dist.all_reduce(reduced)
                    values = dict(zip(keys, (reduced / world).tolist()))
                peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 2**30
                                    if device.type == "cuda" else 0.0, device=device)
                if world > 1:
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    record = {"method": args.method, "step": step,
                              "images_presented": step * config["batch_size"],
                              "elapsed_seconds": time.monotonic() - started,
                              "peak_gpu_gib": float(peak), **values}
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
                    state = {"method": args.method, "model": model.state_dict(),
                             "rng": states, "denoiser_init": str(args.denoiser_init) if args.denoiser_init else None}
                    save(args.out / "last.pt", state)
                    save(args.out / f"step_{step:07d}.pt", state)
                if world > 1:
                    dist.barrier()
    finally:
        if history is not None:
            history.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

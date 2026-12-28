"""Train discrete R-MGM or the matched R-WGF-Sinkhorn generator."""

import argparse
import json
from pathlib import Path

import torch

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
    device = torch.device(args.device)
    torch.manual_seed(config["seed"])
    train, _ = data_split(args.archive, config["valid_size"], config["seed"])
    model = RMGM(config, device) if args.method == "rmgm" else RWGF(config, device)
    if args.denoiser_init:
        state = torch.load(args.denoiser_init, map_location=device, weights_only=True)
        if any(state["config"][k] != config[k] for k in
               ("base", "dropout", "sigma_data", "sigma_init")):
            raise ValueError("Denoiser architecture mismatch")
        if args.method == "rmgm":
            model.initialize_from_denoiser(state["denoiser"])
        else:
            model.generator.load_state_dict(state["denoiser"])
            model.ema.load_state_dict(state["denoiser"])
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state["method"] != args.method:
            raise ValueError("Checkpoint method mismatch")
        model.load_state_dict(state["model"])
        restore_rng(state["rng"])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "history.jsonl").open("a" if args.resume else "w") as history:
        while model.step < args.steps:
            values = model.update(batch(train, config["batch_size"], device))
            step = model.step
            if step % config["log_every"] == 0 or step == args.steps:
                record = {"method": args.method, "step": step,
                          "images_presented": step * config["batch_size"], **values}
                history.write(json.dumps(record) + "\n")
                history.flush()
                print(record, flush=True)
            if step % config["checkpoint_every"] == 0 or step == args.steps:
                state = {"method": args.method, "model": model.state_dict(),
                         "rng": rng_state(), "denoiser_init": str(args.denoiser_init) if args.denoiser_init else None}
                save(args.out / "last.pt", state)
                save(args.out / f"step_{step:07d}.pt", state)


if __name__ == "__main__":
    main()

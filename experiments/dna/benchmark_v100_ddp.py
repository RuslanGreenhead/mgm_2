"""Measure the batch-128 warm-start pilot on two or four GPUs in one node."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from experiments.dna import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--denoiser-init", type=Path, required=True)
    parser.add_argument("--sei-data-dir", type=Path, required=True)
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if world_size not in (2, 4) or local_world_size != world_size:
        parser.error("Launch with torchrun and two or four processes on one node")

    rank = int(os.environ["RANK"])
    # Each process reads an independent copy of the same benchmark configuration.
    base = train.ROOT / "configs/dna/rmgm_b128_warmup_pilot.json"
    config = train.load_config(base)
    if config["batch_size"] != 128 or config["critic_steps"] != 5:
        raise ValueError("Expected global batch 128 and five critic updates")
    config.update(epochs=1, critic_warmup=0, log_every=10)

    evaluate = train.evaluate

    def timed_evaluate(*args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = evaluate(*args, **kwargs)
        torch.cuda.synchronize()
        print(f"Validation seconds ({result['examples']} examples): "
              f"{time.perf_counter() - started:.2f}", flush=True)
        return result

    argv = [
        sys.argv[0], "--data", str(args.data), "--output", str(args.output),
        "--denoiser-init", str(args.denoiser_init), "--device", "cuda",
        "--max-steps", "50", "--max-valid-examples", "32",
        "--eval-sei", "--sei-data-dir", str(args.sei_data_dir),
    ]
    if rank == 0:
        print(f"DDP ranks: {world_size}, global batch: {config['batch_size']}, "
              f"batch per GPU: {config['batch_size'] // world_size}", flush=True)
        print(f"Denoiser: {args.denoiser_init}", flush=True)
    try:
        with patch.object(sys, "argv", argv), patch.object(train, "load_config", return_value=config), \
                patch.object(train, "evaluate", timed_evaluate):
            train.main()
    finally:
        print(f"Rank {rank} peak GPU allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
              flush=True)
        print(f"Rank {rank} peak GPU reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
              flush=True)


if __name__ == "__main__":
    main()

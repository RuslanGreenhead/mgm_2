"""Time the upstream denoising loop without modifying its training code."""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from warmup_cifar import GLOBAL_BATCH, main


def benchmark() -> None:
    context = main.make_context("benchmark_warmup", sys.argv[1:])
    rank = int(os.environ["RANK"])
    step = 0
    started = None
    first_timed_step = 10
    last_timed_step = math.ceil(context.params["duration_kimg"] * 1000 / GLOBAL_BATCH)
    if last_timed_step <= first_timed_step:
        raise ValueError("Benchmark duration must exceed the first 10 updates")
    full_steps = math.ceil(50_000_000 / GLOBAL_BATCH)

    def measure(_optimizer, _args, _kwargs):
        nonlocal step, started
        step += 1
        if step not in (first_timed_step, last_timed_step):
            return
        torch.cuda.synchronize()
        torch.distributed.barrier()
        now = time.perf_counter()
        if step == first_timed_step:
            started = now
            return
        seconds_per_update = (now - started) / (last_timed_step - first_timed_step)
        peak_allocated = torch.tensor(torch.cuda.max_memory_allocated(), device="cuda",
                                      dtype=torch.int64)
        torch.distributed.all_reduce(peak_allocated, op=torch.distributed.ReduceOp.MAX)
        if rank == 0:
            print(json.dumps({
                "warmup_benchmark": {
                    "global_batch": GLOBAL_BATCH,
                    "first_timed_step": first_timed_step,
                    "last_timed_step": last_timed_step,
                    "seconds_per_update": seconds_per_update,
                    "images_per_second": GLOBAL_BATCH / seconds_per_update,
                    "estimated_full_hours": full_steps * seconds_per_update / 3600,
                    "max_peak_allocated_gib": peak_allocated.item() / 2**30,
                },
            }), flush=True)

    handle = register_optimizer_step_post_hook(measure)
    try:
        with context:
            main.invoke(context)
        if step != last_timed_step:
            raise RuntimeError(f"Expected {last_timed_step} warmup updates, got {step}")
    finally:
        handle.remove()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    benchmark()

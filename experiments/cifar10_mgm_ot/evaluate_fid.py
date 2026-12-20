"""Evaluate a trusted MGM EMA snapshot with the upstream CIFAR-10 FID routine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import time

import torch

import dnnlib
from metrics.fid import calculate_fid
from torch_utils import distributed as dist
from train import FID_DETECTOR, PRESETS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=50_000)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least two")

    dist.init()
    try:
        device = torch.device("cuda", dist.get_local_rank())
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        with args.network.open("rb") as stream:
            generator = pickle.load(stream)["ema"].to(device).eval().requires_grad_(False)
        dataset = dnnlib.EasyDict(class_name="edm.dataset.ImageFolderDataset",
                                  path=str(args.data), use_labels=False, xflip=False, cache=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        fid = calculate_fid(
            G=generator, dataset_kwargs=dataset, init_sigma=2.5, device=device,
            data_stat=PRESETS["cifar10"]["data_stat"], detector_url=FID_DETECTOR,
            num_samples=args.samples,
        )
        torch.cuda.synchronize()
        metric = "fid50k_full" if args.samples == 50_000 else "fid_smoke"
        dist.print0(json.dumps({"network": str(args.network), metric: fid,
                                "samples": args.samples, "evaluation_seconds": time.perf_counter() - started}))
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

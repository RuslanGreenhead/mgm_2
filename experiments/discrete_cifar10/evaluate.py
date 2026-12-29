"""Evaluate decoded EMA draws with a pinned local Inception detector and FID stats."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

from rmgm.discrete_cifar10.geometry import decode
from experiments.discrete_cifar10.sampling import indexed_noise, load_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.samples < 2 or args.batch < 1 or args.seed < 0:
        parser.error("samples must be at least two, batch positive, and seed nonnegative")
    device = torch.device(args.device)
    model, kind, step = load_generator(args.checkpoint, device)
    detector = torch.jit.load(args.detector, map_location=device).eval()
    with np.load(args.reference) as reference:
        real_mean, real_cov = reference["mu"], reference["sigma"]
    sum_features = None
    outer = None
    probabilities = []
    with torch.no_grad():
        for start in range(0, args.samples, args.batch):
            n = min(args.batch, args.samples - start)
            noise = indexed_noise(args.seed, range(start, start + n), device)
            images = decode(model(noise))
            features = detector(images, return_features=True).double()
            if sum_features is None:
                dimension = features.shape[1]
                if real_mean.shape != (dimension,) or real_cov.shape != (dimension, dimension):
                    raise ValueError("FID reference dimension does not match detector features")
                sum_features = torch.zeros(dimension, device=device, dtype=torch.float64)
                outer = torch.zeros(dimension, dimension, device=device, dtype=torch.float64)
            # The retained StyleGAN Inception returns class probabilities here.
            probabilities.append(detector(images, no_output_bias=True).float().cpu())
            sum_features += features.sum(0)
            outer += features.T @ features
    mean = (sum_features / args.samples).cpu().numpy()
    covariance = (outer / args.samples).cpu().numpy() - np.outer(mean, mean)
    root = scipy.linalg.sqrtm(covariance @ real_cov)
    fid = float(np.real(np.sum((mean - real_mean) ** 2) + np.trace(covariance + real_cov - 2 * root)))
    p = torch.cat(probabilities)
    scores = []
    for part in torch.tensor_split(p, min(10, len(p))):
        marginal = part.mean(0)
        scores.append(torch.exp((part * (part.clamp_min(1e-12).log()
                                          - marginal.clamp_min(1e-12).log())).sum(-1).mean()))
    scores = torch.stack(scores)
    print(json.dumps({"checkpoint": str(args.checkpoint), "kind": kind, "step": step,
                      "samples": args.samples,
                      "seed": args.seed, "fid": fid, "is": float(scores.mean()),
                      "is_split_std": float(scores.std(unbiased=False))}))


if __name__ == "__main__":
    main()

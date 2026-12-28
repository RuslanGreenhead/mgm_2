"""Evaluate decoded EMA draws with a pinned local Inception detector and FID stats."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

from rmgm.discrete_cifar10.geometry import decode
from rmgm.discrete_cifar10.networks import Generator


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
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)["model"]
    config = state["config"]
    model = Generator(config["base"], config["dropout"], config["sigma_data"],
                      config["sigma_init"]).to(device).eval()
    model.load_state_dict(state["ema"])
    detector = torch.jit.load(args.detector, map_location=device).eval()
    with np.load(args.reference) as reference:
        real_mean, real_cov = reference["mu"], reference["sigma"]
    rng = torch.Generator(device=device).manual_seed(args.seed)
    sum_features = torch.zeros(2048, device=device, dtype=torch.float64)
    outer = torch.zeros(2048, 2048, device=device, dtype=torch.float64)
    probabilities = []
    with torch.no_grad():
        for start in range(0, args.samples, args.batch):
            n = min(args.batch, args.samples - start)
            noise = torch.randn((n, 3, 32, 32), device=device, generator=rng)
            images = decode(model(noise))
            features = detector(images, return_features=True).double()
            logits = detector(images).float()
            probabilities.append(logits.softmax(-1).cpu())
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
    print(json.dumps({"checkpoint": str(args.checkpoint), "samples": args.samples,
                      "seed": args.seed, "fid": fid, "is": float(scores.mean()),
                      "is_split_std": float(scores.std(unbiased=False))}))


if __name__ == "__main__":
    main()

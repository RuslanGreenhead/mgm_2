"""Compare warmup checkpoints on fixed-noise held-out grasp denoising."""

import argparse
import json
import math
from pathlib import Path

import torch

from rmgm.grasp.data import sha256
from rmgm.grasp.geometry import log
from rmgm.grasp_sdf.data import SDFData
from rmgm.grasp_sdf.models import PoseDenoiser, noisy_pose


def score_object(model, obj, half_extent, sigma, repeats, batch_size, seed, limit):
    """Use the same validation poses and corruption draws for every checkpoint."""
    selected = obj["indices"]["val"]
    if limit:
        selected = selected[:limit]
    count = 0
    totals = {"raw_pose_mse": 0.0, "input_raw_pose_mse": 0.0,
              "rotation_deg": 0.0, "translation_cm": 0.0}
    rng = torch.Generator(device=selected.device).manual_seed(seed)
    with torch.no_grad():
        for _ in range(repeats):
            for chosen in selected.split(batch_size):
                n = len(chosen)
                if not n:
                    continue
                rotation, translation = obj["r"][chosen], obj["p"][chosen]
                noise = torch.full((n, 1), sigma, device=selected.device)
                noisy_r, noisy_p = noisy_pose(rotation, translation, noise, rng)
                pred_r, pred_p = model(noisy_r, noisy_p, noise,
                                       obj["sdf"].expand(n, -1, -1, -1), obj["scale"].expand(n))
                angular = log(pred_r.transpose(-1, -2) @ rotation)
                input_angular = log(noisy_r.transpose(-1, -2) @ rotation)
                linear = pred_p - translation
                totals["raw_pose_mse"] += float((angular.square().sum(-1) +
                                                 linear.square().sum(-1)).sum() / 6)
                totals["input_raw_pose_mse"] += float((input_angular.square().sum(-1) +
                                                       (noisy_p - translation).square().sum(-1)).sum() / 6)
                totals["rotation_deg"] += float(angular.norm(dim=-1).sum() * (180 / math.pi))
                totals["translation_cm"] += float((linear * half_extent).norm(dim=-1).sum() * 100)
                count += n
    if not count:
        raise ValueError(f"No validation poses for {obj['id']}")
    result = {key: value / count for key, value in totals.items()}
    result["edm_weighted_loss"] = result["raw_pose_mse"] * (
        (sigma * sigma + model.sigma_data**2) / (sigma * model.sigma_data)**2)
    result.update(object=obj["id"], sigma=sigma, pose_noise_draws=count)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sigmas", nargs="+", type=float, default=(0.3, 1.0, 2.0, 2.5))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-per-object", type=int, default=0)
    parser.add_argument("--seed", type=int, default=71921)
    parser.add_argument("--out")
    args = parser.parse_args()
    if min(args.sigmas) <= 0 or args.repeats < 1 or args.batch_size < 1 or args.limit_per_object < 0:
        parser.error("Sigmas, repeats, and batch size must be positive")
    torch.set_num_threads(2)
    data = SDFData(args.manifest, args.device)
    low = torch.tensor(data.manifest["translation_min"], device=args.device)
    high = torch.tensor(data.manifest["translation_max"], device=args.device)
    half_extent = (high - low) / 2
    manifest_hash = sha256(args.manifest)
    reports = []
    for checkpoint in args.checkpoints:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash or state["sigma_max"] != 2.5:
            raise ValueError(f"Warmup data or noise ceiling changed: {checkpoint}")
        model = PoseDenoiser(state["config"]["width"]).to(args.device).eval()
        model.load_state_dict(state["denoiser"])
        for object_index, obj in enumerate(data.objects):
            for sigma_index, sigma in enumerate(args.sigmas):
                result = score_object(model, obj, half_extent, sigma, args.repeats,
                                      args.batch_size, args.seed + 10000 * object_index +
                                      1000 * sigma_index, args.limit_per_object)
                result.update(checkpoint=str(Path(checkpoint).resolve()), step=state["step"])
                reports.append(result)
                print(json.dumps(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()

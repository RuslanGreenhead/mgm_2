"""Inspect saved R-MGM pilot checkpoints without changing training state."""

import argparse
import json
import math
from pathlib import Path

import torch

from rmgm.grasp.data import sha256
from rmgm.grasp_sdf.data import SDFData
from rmgm.grasp_sdf.models import (DirectPoseCritic, PoseDenoiser,
                                  draw_mgm, make_mgm_model)
from rmgm.grasp_sdf.train import mgm_loss


def gradient_norm(module):
    """Euclidean norm of all finite and nonfinite parameter gradients."""
    squares = [parameter.grad.detach().square().sum()
               for parameter in module.parameters() if parameter.grad is not None]
    return math.sqrt(float(torch.stack(squares).sum())) if squares else 0.0


def fixed_batch_losses(model, critic, data, config, batch_size, seed, device):
    """Measure critic and generator loss and gradients on repeatable draws."""
    pairing = {"mgm": "independent", "mgm_matched_prior": "independent",
               "mgm_ot_exact": "exact",
               "mgm_ot_sinkhorn": "sinkhorn"}[config["method"]]
    shared = (pairing, config["translation_weight"], config["critic_noise"],
              config["ot_epsilon"], config["method"])
    critic.zero_grad(set_to_none=True)
    rng = torch.Generator(device=device).manual_seed(seed)
    critic_loss = mgm_loss(model, critic, data.batch(batch_size, rng), rng, True, *shared)
    critic_loss.backward()
    critic_grad = gradient_norm(critic)

    critic.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    rng.manual_seed(seed)
    generator_loss = mgm_loss(model, critic, data.batch(batch_size, rng), rng, False, *shared)
    generator_loss.backward()
    generator_grad = gradient_norm(model)
    return {"critic_loss": float(critic_loss.detach()), "critic_grad_norm": critic_grad,
            "generator_loss": float(generator_loss.detach()),
            "generator_grad_norm": generator_grad}


@torch.no_grad()
def proposal_stats(method, model, obj, samples, seed, device):
    """Check whether proposals have escaped the normalized grasp region."""
    rng = torch.Generator(device=device).manual_seed(seed)
    sdf = obj["sdf"].expand(samples, -1, -1, -1)
    scale = obj["scale"].expand(samples)
    _, translation = draw_mgm(method, model, sdf, scale, rng)
    radius = translation.norm(dim=-1)
    real = obj["p"][obj["indices"]["val"]]
    return {"object": obj["id"], "samples": samples,
            "generated_translation_norm_median": float(radius.median()),
            "generated_translation_norm_p90": float(torch.quantile(radius, 0.9)),
            "generated_outside_train_box_fraction": float((translation.abs() > 1).any(-1).float().mean()),
            "reference_outside_train_box_fraction": float((real.abs() > 1).any(-1).float().mean()),
            "generated_translation_mean": translation.mean(0).tolist(),
            "generated_translation_std": translation.std(0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.batch_size < 1 or args.samples < 2:
        parser.error("Use a positive batch size and at least two proposals")
    torch.set_num_threads(2)
    data = SDFData(args.manifest, args.device)
    manifest_hash = sha256(args.manifest)
    reports = []
    for checkpoint in args.checkpoints:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash or not state["method"].startswith("mgm"):
            raise ValueError(f"Checkpoint is not R-MGM on this data: {checkpoint}")
        config = dict(state["config"], method=state["method"])
        model = make_mgm_model(config["method"], config["width"]).to(args.device).eval()
        critic = (DirectPoseCritic(config["width"]) if config["method"] == "mgm_matched_prior"
                  else PoseDenoiser(config["width"])).to(args.device).eval()
        model.load_state_dict(state["model"])
        critic.load_state_dict(state["critic"])
        report = {"checkpoint": str(Path(checkpoint).resolve()), "step": state["step"]}
        report.update(fixed_batch_losses(model, critic, data, config, args.batch_size,
                                         args.seed, args.device))
        report["objects"] = [proposal_stats(config["method"], model, obj, args.samples,
                                             args.seed + index, args.device)
                             for index, obj in enumerate(data.objects)]
        reports.append(report)
        print(json.dumps(report), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()

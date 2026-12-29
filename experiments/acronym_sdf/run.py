"""Prepare, train, and evaluate the matched SDF grasp experiment."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rmgm.grasp.data import sha256, write_json
from rmgm.grasp.evaluation import product_distance2, static_geometry
from rmgm.grasp_sdf.data import SDFData, prepare
from rmgm.grasp_sdf.models import make_mgm_model
from rmgm.grasp_sdf.train import fit, native_model, sample


METHODS = ("mgm", "mgm_matched_prior", "mgm_ot_exact", "mgm_ot_sinkhorn", "rfm", "rmf_mt_native")


def evaluate(args):
    """Score common unfiltered samples against held-out positive poses."""
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if sha256(args.manifest) != state["manifest_sha256"]:
        raise ValueError("Checkpoint and evaluation manifests differ")
    method = state["method"]
    data = SDFData(args.manifest, args.device)
    model = (make_mgm_model(method, state["config"]["width"]) if method.startswith("mgm") else
             native_model(state["config"]["width"], state["config"]["batch"]))
    model.load_state_dict(state["model"])
    model.to(args.device).eval()
    if method == "rmf_mt_native":
        model.double()
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    low = np.asarray(data.manifest["translation_min"])
    high = np.asarray(data.manifest["translation_max"])
    results = []
    for object_id, obj in enumerate(data.objects):
        selected = obj["indices"][args.split]
        if len(selected) < 2:
            continue
        dtype = next(model.parameters()).dtype
        sdf = obj["sdf"].expand(args.samples, -1, -1, -1).to(dtype)
        scale = obj["scale"].expand(args.samples).to(dtype)
        started = time.perf_counter()
        with torch.no_grad():
            rotation, translation = sample(method, model, sdf, scale, rng, args.steps)
        sampling_seconds = time.perf_counter() - started
        real_r = obj["r"][selected].cpu().numpy()
        real_p = obj["p"][selected].cpu().numpy()
        made_r, made_p = rotation.cpu().numpy(), translation.cpu().numpy()
        m = min(len(real_r), args.samples)
        real_r, real_p = real_r[:m], real_p[:m]
        xx = product_distance2(made_r, made_p, made_r, made_p)
        yy = product_distance2(real_r, real_p, real_r, real_p)
        xy = product_distance2(made_r, made_p, real_r, real_p)
        mmd_values = []
        for bandwidth in (0.5, 1., 2., 4.):
            kernel = lambda d: np.exp(-d / (2 * bandwidth * bandwidth))
            mmd_values.append((kernel(xx).sum() - len(xx)) / (len(xx) * (len(xx)-1)) +
                              (kernel(yy).sum() - len(yy)) / (len(yy) * (len(yy)-1)) -
                              2 * kernel(xy).mean())
        nearest = xy.argmin(1)
        degrees = np.degrees(Rotation.from_matrix(np.transpose(made_r, (0, 2, 1)) @ real_r[nearest]).magnitude())
        physical_made = 0.5 * (made_p + 1) * (high-low) + low + np.asarray(obj["centroid"])
        physical_real = 0.5 * (real_p + 1) * (high-low) + low + np.asarray(obj["centroid"])
        translation_cm = 100 * np.linalg.norm(physical_made - physical_real[nearest], axis=-1)
        # Balance the two classes for 1-NN even when more proposals are sampled.
        balanced_xx = xx[:m, :m]
        balanced_xy = xy[:m]
        same = np.block([[balanced_xx, balanced_xy], [balanced_xy.T, yy]])
        np.fill_diagonal(same, np.inf)
        labels = np.r_[np.zeros(m, dtype=int), np.ones(m, dtype=int)]
        one_nna = np.mean(labels[same.argmin(1)] == labels)
        metric = {"object": obj["id"], "mmd2_unbiased_four_kernel": float(np.mean(mmd_values)),
                  "nearest_reference_rotation_deg": float(degrees.mean()),
                  "nearest_reference_translation_cm": float(translation_cm.mean()),
                  "one_nna": float(one_nna), "sampling_seconds": sampling_seconds,
                  "nfe": args.steps, "samples": args.samples, "reference": m, "split": args.split}
        if args.collision_samples:
            geometry_count = min(args.collision_samples, m)
            geometry = static_geometry(obj, made_r[:geometry_count],
                                       physical_made[:geometry_count],
                                       args.official_gripper)
            reference_geometry = static_geometry(obj, real_r[:geometry_count],
                                                 physical_real[:geometry_count],
                                                 args.official_gripper)
            metric["static_feasible_fraction"] = geometry["author_static_feasible_pose_fraction"]
            metric["franka_collision_fraction"] = geometry.get("official_franka_mesh_collision_fraction")
            metric["static_proxy_percent"] = 100 * metric["static_feasible_fraction"]
            metric["full_collision_percent"] = (100 * metric["franka_collision_fraction"]
                                                if metric["franka_collision_fraction"] is not None else None)
            metric["reference_static_proxy_percent"] = 100 * reference_geometry["author_static_feasible_pose_fraction"]
            reference_full_collision = reference_geometry.get("official_franka_mesh_collision_fraction")
            metric["reference_full_collision_percent"] = (100 * reference_full_collision
                                                          if reference_full_collision is not None else None)
            metric["geometry_draws"] = geometry_count
        results.append(metric)
    report = {"method": method, "checkpoint": str(Path(args.checkpoint).resolve()),
              "protocol": data.manifest["protocol"], "metrics": results,
              "parameters": sum(p.numel() for p in model.parameters()),
              "physical_success_measured": False}
    write_json(args.out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", required=True, help="Existing raw ACRONYM split manifest")
    prep.add_argument("--out", required=True)
    prep.add_argument("--sdf-size", type=int, default=32)
    train = sub.add_parser("train")
    train.add_argument("--manifest", required=True)
    train.add_argument("--method", choices=METHODS, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="cpu")
    train.add_argument("--cpu-threads", type=int, default=2)
    train.add_argument("--width", type=int, default=512)
    train.add_argument("--batch", type=int, default=128)
    train.add_argument("--iterations", type=int, default=50000)
    train.add_argument("--denoiser-steps", type=int, default=1000)
    train.add_argument("--denoiser-init", help="Use the same completed warmup for all MGM pairing arms")
    train.add_argument("--warmup-only", action="store_true")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--critic-warmup", type=int, default=500)
    train.add_argument("--critic-steps", type=int, default=5)
    train.add_argument("--critic-noise", type=float, default=0.02)
    train.add_argument("--translation-weight", type=float, default=1.0)
    train.add_argument("--ot-epsilon", type=float, default=0.5)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--save-every", type=int, default=500)
    train.add_argument("--monitor", action="store_true", help="Evaluate and render held-out proposals during training")
    train.add_argument("--official-gripper", help="Collision mesh required for monitored validation")
    train.add_argument("--val-every", type=int, default=500)
    train.add_argument("--snapshot-every", type=int, default=500)
    train.add_argument("--eval-samples", type=int, default=512)
    train.add_argument("--collision-samples", type=int, default=100)
    train.add_argument("--figure-draws", type=int, default=48)
    train.add_argument("--eval-seed", type=int, default=96231)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--manifest", required=True)
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--split", choices=("val", "test"), default="val")
    ev.add_argument("--samples", type=int, default=512)
    ev.add_argument("--collision-samples", type=int, default=100)
    ev.add_argument("--official-gripper")
    ev.add_argument("--steps", type=int, default=1)
    ev.add_argument("--seed", type=int, default=96231)
    ev.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "train" and args.monitor:
        counts = (args.save_every, args.val_every, args.snapshot_every,
                  args.eval_samples, args.collision_samples, args.figure_draws)
        if not args.official_gripper or not Path(args.official_gripper).is_file():
            parser.error("Monitored training requires an existing --official-gripper mesh")
        if min(counts) < 1 or args.eval_samples < 2 or args.val_every % args.save_every or \
                args.snapshot_every % args.val_every or \
                (args.method.startswith("mgm") and args.critic_warmup < 1):
            parser.error("Use positive monitor sizes, >=2 evaluation samples, "
                         "val_every divisible by save_every, and snapshot_every divisible by val_every")
    if args.command == "prepare":
        result = prepare(args.manifest, args.out, args.sdf_size)
        print(json.dumps({"objects": len(result["objects"]), "manifest": str(Path(args.out) / "manifest.json")}))
    elif args.command == "train":
        print(fit(args))
    else:
        print(json.dumps(evaluate(args)))


if __name__ == "__main__":
    main()

"""Explicit local/cluster commands for the two-object ACRONYM comparison."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())


def command(root, task, method=None, seed=0, stage="pilot", split="val", steps=None,
            device="cpu", gpu_release=False):
    root = Path(root).expanduser().resolve()
    base = [sys.executable, "-m", "rmgm.grasp.cli"]
    if task == "prepare":
        return base + ["prepare", "--grasps-root", str(root / "data/examples/grasps"),
                       "--mesh-root", str(root / "data/examples"), "--out", str(root / "prepared"),
                       "--license-record", str(root / "download_manifest.json"),
                       "--seed", str(CONFIG["split_seed"]), "--smoke-only",
                       "--protocol", "within_object_heldout_pose"]
    if method not in CONFIG["methods"] or seed not in CONFIG["train_seeds"]:
        raise ValueError("Method and seed must occur in config.json")
    if stage not in CONFIG["stages"]:
        raise ValueError("Unknown stage")
    run = root / "runs" / stage / method / f"seed{seed}"
    flags = ["--device", device, "--allow-smoke-data"]
    if gpu_release:
        flags += ["--gpu-release"]
    if task == "train":
        shared = CONFIG["shared"] if stage != "smoke" else {**CONFIG["shared"], "batch": 8, "width": 16}
        args = base + ["train", "--manifest", str(root / "prepared/manifest.json"),
                       "--method", method, "--seed", str(seed), "--iterations",
                       str(CONFIG["stages"][stage]), "--batch", str(shared["batch"]),
                       "--width", str(shared["width"]), "--lr", str(shared["lr"]),
                       "--translation-weight", str(shared["translation_weight"]),
                       "--save-every", "500", "--out", str(run)]
        if method.startswith("mgm"):
            mgm = CONFIG["mgm"] if stage != "smoke" else {
                **CONFIG["mgm"], "generator_warmup": 1, "critic_warmup": 1,
                "critic_steps": 2}
            args += ["--generator-warmup", str(mgm["generator_warmup"]),
                     "--warmup", str(mgm["critic_warmup"]),
                     "--critic-steps", str(mgm["critic_steps"]),
                     "--critic-noise", str(mgm["critic_noise"]),
                     "--ot-epsilon", str(mgm["ot_epsilon"]),
                     "--ot-iterations", str(mgm["ot_iterations"]),
                     "--ot-tolerance", str(mgm["ot_tolerance"])]
        if (run / "last.pt").exists():
            args.append("--resume")
        return args + flags
    if task == "evaluate":
        if split not in ("val", "test"):
            raise ValueError("Evaluation split must be val or test")
        if steps is None:
            steps = 50 if method == "rfm" else 1
        if steps not in (CONFIG["evaluation"]["rfm_steps"] if method == "rfm" else [1]):
            raise ValueError("Invalid inference step count for method")
        ev = CONFIG["evaluation"]
        return base + ["evaluate", "--checkpoint", str(run / "last.pt"),
                       "--split", split, "--samples", str(ev["samples"]),
                       "--collision-samples", str(ev["collision_samples"]),
                       "--eval-seed", str(ev["eval_seed"]), "--steps", str(steps),
                       "--official-gripper", str(root / "data/franka_gripper_collision_mesh.stl"),
                       "--out", str(run / f"eval_{split}_nfe{steps}")] + flags
    raise ValueError("Unknown task")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--root", default=os.environ.get("RMGM_ACRONYM_ROOT", str(Path.home() / "acronym")))
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=tuple(CONFIG["stages"]), default="pilot")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-release", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    argv = command(args.root, args.task, args.method, args.seed, args.stage,
                   args.split, args.steps, args.device, args.gpu_release)
    if args.print_only:
        print(" ".join(argv))
    else:
        subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()

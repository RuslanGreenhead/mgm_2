"""One-allocation screen: warmup samples/FID, then three matched R-MGM pilots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from experiments.discrete_cifar10.common import load_config


MGM_REFERENCE = "https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz"
MGM_DETECTOR = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"


def resolve_assets(root: Path, detector: Path | None, reference: Path | None):
    """Use the same cached detector and reference requested by MGM's CIFAR code."""
    if detector and reference:
        return detector, reference
    sys.path.insert(0, str(root / "external/mgm-author"))
    from dnnlib.util import open_url
    if detector is None:
        detector = Path(open_url(MGM_DETECTOR, return_filename=True))
    if reference is None:
        reference = Path(open_url(MGM_REFERENCE, return_filename=True))
    return detector, reference


def command(arguments: list[str], capture_json: bool = False):
    print("+", " ".join(arguments), flush=True)
    if not capture_json:
        subprocess.run(arguments, check=True)
        return None
    output = subprocess.run(arguments, text=True, capture_output=True)
    print(output.stdout, end="", flush=True)
    if output.stderr:
        print(output.stderr, file=sys.stderr, flush=True)
    output.check_returncode()
    return json.loads(output.stdout.strip().splitlines()[-1])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(checkpoint: Path, name: str, args, detector: Path, reference: Path):
    metric_path = args.out / "metrics" / f"{name}.json"
    if metric_path.exists():
        return json.loads(metric_path.read_text())
    result = command([sys.executable, "-m", "experiments.discrete_cifar10.evaluate",
                      "--checkpoint", str(checkpoint), "--detector", str(detector),
                      "--reference", str(reference), "--samples", str(args.samples),
                      "--seed", str(args.seed), "--device", args.device], True)
    metric_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def grid(checkpoints: list[Path], output: Path, args):
    if output.exists():
        return
    command([sys.executable, "-m", "experiments.discrete_cifar10.sample_grid",
             "--checkpoints", *map(str, checkpoints), "--indices", args.indices,
             "--seed", str(args.seed), "--out", str(output), "--device", args.device,
             "--save-images"])


def train(name: str, warmup: Path | None, args) -> Path:
    run = args.out / name
    final = run / f"step_{args.pilot_steps:07d}.pt"
    if final.exists():
        return final
    def run_to(target: int):
        arguments = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                     "--nproc_per_node=2", "-m", "experiments.discrete_cifar10.train",
                     "--method", "rmgm", "--config", str(args.config),
                     "--archive", str(args.archive), "--out", str(run),
                     "--steps", str(target), "--device", args.device]
        latest = run / "last.pt"
        if latest.exists():
            arguments += ["--resume", str(latest)]
        elif warmup is not None:
            arguments += ["--denoiser-init", str(warmup)]
        command(arguments)

    if not (run / "last.pt").exists() and args.pilot_steps > 20:
        run_to(20)  # Catch GPU memory/gradient failures before a long pilot.
    run_to(args.pilot_steps)
    if not final.exists():
        raise FileNotFoundError(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--warmup-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--pilot-steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--indices", default="0,7,42,105,230,511,1024,4095")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.samples < 2 or args.pilot_steps < 1:
        parser.error("samples and pilot-steps must be positive")
    if not torch.cuda.is_available() and args.device == "cuda":
        parser.error("CUDA is unavailable")
    load_config(args.config)
    warmups = {"warmup_1m": args.warmup_root / "denoiser_0004000.pt",
               "warmup_2m": args.warmup_root / "denoiser_0008000.pt",
               "warmup_4m": args.warmup_root / "denoiser_0015625.pt"}
    for checkpoint in warmups.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics").mkdir(exist_ok=True)
    os.environ.setdefault("DNNLIB_CACHE_DIR", str(Path.home() / "cifar10/cache"))
    detector, reference = resolve_assets(args.repo, args.detector, args.reference)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=args.repo,
                              check=True, text=True, capture_output=True).stdout.strip()
    manifest = {"config": load_config(args.config), "pilot_steps": args.pilot_steps,
                "global_batch": load_config(args.config)["batch_size"],
                "samples_per_fid": args.samples, "sampling_seed": args.seed,
                "detector": str(detector), "detector_sha256": sha256(detector),
                "reference": str(reference), "reference_sha256": sha256(reference),
                "warmups": {name: str(path) for name, path in warmups.items()},
                "torch_version": torch.__version__, "code_revision": revision}
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    grid(list(warmups.values()), args.out / "warmup_grid.png", args)
    summary = {name: evaluate(path, name, args, detector, reference)
               for name, path in warmups.items()}
    pilots = {"rmgm_scratch": None, "rmgm_1m": warmups["warmup_1m"],
              "rmgm_4m": warmups["warmup_4m"]}
    finals = {name: train(name, warmup, args) for name, warmup in pilots.items()}
    grid(list(finals.values()), args.out / f"joint_grid_step{args.pilot_steps}.png", args)
    summary.update({name: evaluate(path, f"{name}_step{args.pilot_steps}", args, detector, reference)
                    for name, path in finals.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "summary": summary}), flush=True)


if __name__ == "__main__":
    main()

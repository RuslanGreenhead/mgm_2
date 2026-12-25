"""Launch the pinned CIFAR-10 warmup, MGM runs, and FID evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPEC = json.loads((HERE / "configs/cifar10.json").read_text())
AUTHOR = REPO / "external/mgm-author"
PATCHED = REPO / "external/mgm-author-ot"


def require_file(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing input: {path}")


def launcher(gpus: int) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc-per-node={gpus}"]


def execute(command: list[str], checkout: Path, env: dict[str, str],
            progress_dir: Path | None = None) -> None:
    if not (checkout / "train.py").is_file():
        raise ValueError("Run experiments/cifar10_mgm_ot/setup.sh first")
    print("Launching:", shlex.join(command), flush=True)
    if progress_dir is None:
        subprocess.run(command, cwd=checkout, env=env, check=True)
        return
    reporter = [sys.executable, str(HERE / "report.py"), str(progress_dir),
                "--follow", "--interval", "10"]
    monitor = subprocess.Popen(reporter, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        subprocess.run(command, cwd=checkout, env=env, check=True)
    finally:
        monitor.terminate()
        monitor.wait()
        subprocess.run(reporter[:-3], check=True)


def record_launch(output: Path, metadata: dict, resume: bool) -> None:
    record = output / "launch.json"
    if resume:
        require_file(record)
        previous = json.loads(record.read_text())
        old_command = previous["command"]
        new_command = metadata["command"]
        old_duration = [arg for arg in old_command if arg.startswith("--duration=")]
        new_duration = [arg for arg in new_command if arg.startswith("--duration=")]
        if (len(old_duration) != 1 or len(new_duration) != 1
                or {**previous, "command": [arg for arg in old_command if not arg.startswith("--duration=")]}
                != {**metadata, "command": [arg for arg in new_command if not arg.startswith("--duration=")]}
                or float(new_duration[0].split("=", 1)[1]) < float(old_duration[0].split("=", 1)[1])):
            raise ValueError(f"Resume settings differ from {record}")
        states = [int(match.group(1)) for path in output.glob("training-state-*.pt")
                  if (match := re.fullmatch(r"training-state-(\d+)\.pt", path.name))]
        if not states:
            raise ValueError(f"No resumable training state in {output}")
        if float(new_duration[0].split("=", 1)[1]) * 1000 <= max(states):
            raise ValueError("Resume duration must exceed the latest training-state kimg")
        if previous != metadata:
            with (output / "launch-history.jsonl").open("a") as stream:
                stream.write(json.dumps(previous) + "\n")
            record.write_text(json.dumps(metadata, indent=2) + "\n")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    record.write_text(json.dumps(metadata, indent=2) + "\n")


def warmup_timing(dataset: Path, output: Path, kimg: int, batch_gpu: int,
                  env: dict[str, str]) -> Path:
    execute(launcher(2) + [
        str(HERE / "benchmark_warmup.py"), f"--data={dataset}", f"--outdir={output}",
        f"--duration-kimg={kimg}", f"--batch-gpu={batch_gpu}", f"--seed={SPEC['warmup_seed']}",
    ], AUTHOR, {**env, "PYTHONPATH": str(AUTHOR)})
    snapshot = output / f"network-snapshot-{kimg:06d}.pkl"
    require_file(snapshot)
    return snapshot


def report_training_timing(output: Path, recipe: str) -> None:
    stats = [json.loads(line) for line in (output / "stats.jsonl").read_text().splitlines()]
    # Skip the first tick, which includes kernel setup. Weight the last tick by
    # its actual number of images because it can be shorter than earlier ticks.
    previous_kimg = stats[0]["Progress/kimg"]["mean"]
    steady_kimg = 0.0
    seconds = 0.0
    for tick in stats[1:]:
        kimg = tick["Progress/kimg"]["mean"]
        steady_kimg += kimg - previous_kimg
        seconds += tick["Timing/sec_per_tick"]["mean"]
        previous_kimg = kimg
    seconds_per_update = seconds / (steady_kimg * 1000 / SPEC["batch"])
    summary = {"recipe": recipe, "seconds_per_joint_update": seconds_per_update,
               "estimated_full_training_hours":
                   seconds_per_update * SPEC["duration_mimg"] * 1_000_000 / SPEC["batch"] / 3600}
    (output / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"mgm_training_benchmark": summary}), flush=True)


def smoke_suite(dataset: Path, output: Path, env: dict[str, str]) -> None:
    """Run two passes over CIFAR-10 per stage on the same GPU allocation."""
    kimg = 100
    checkpoint = warmup_timing(dataset, output / "warmup", kimg, 64, env)
    names = ("exact-1to1", "sinkhorn-1to1")
    for name in names:
        recipe = SPEC["recipes"][name]
        run_dir = output / name
        command = launcher(2) + [
            "train.py", "--preset=cifar10", f"--data={dataset}", f"--outdir={run_dir}",
            f"--checkpoint={checkpoint}", f"--duration={kimg / 1000}",
            f"--seed={SPEC['seed']}", f"--batch={SPEC['batch']}",
            f"--critic-steps-per-g={recipe['critic_steps']}", f"--noise={SPEC['noise']}",
            "--noise-on-generator=false", "--interpolant=linear", "--skip-fid",
            f"--pairing={recipe['pairing']}",
        ]
        if recipe["pairing"] == "sinkhorn":
            command += [f"--ot-epsilon={recipe['epsilon']}", f"--ot-iterations={recipe['iterations']}"]
        revision = (HERE / "upstream.rev").read_text().strip()
        record_launch(run_dir, {"upstream_revision": revision, "command": command}, resume=False)
        execute(command, PATCHED, env)
        report_training_timing(run_dir, name)
    for name in names:
        run_dir = output / name
        network = run_dir / f"network-snapshot-{kimg:06d}.pkl"
        require_file(network)
        with (run_dir / "fid-smoke.log").open("w") as fid_log:
            command = launcher(2) + [
                str(HERE / "evaluate_fid.py"), "--data", str(dataset), "--network", str(network),
                "--samples", "4096",
            ]
            subprocess.run(command, cwd=AUTHOR, env={**env, "PYTHONPATH": str(AUTHOR)},
                           stdout=fid_log, check=True)
        print((run_dir / "fid-smoke.log").read_text(), end="", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Data, cache and run directory")
    sub = parser.add_subparsers(dest="stage", required=True)
    prepare = sub.add_parser("prepare", help="Convert the CIFAR-10 archive and cache FID assets")
    prepare.add_argument("--archive", type=Path, required=True)
    warmup = sub.add_parser("warmup", help="Run the authors' EDM warmup")
    warmup.add_argument("--gpus", type=int, default=8)
    warmup.add_argument("--batch-gpu", type=int, help="Microbatch size per GPU")
    warmup.add_argument("--resume", action="store_true")
    benchmark = sub.add_parser("warmup-benchmark", help="Time 63 denoising updates on two GPUs")
    benchmark.add_argument("--batch-gpu", type=int, default=64, help="Microbatch size per GPU")
    sub.add_parser("smoke-suite", help="Run denoising, both OT arms, and reduced-sample FID on two GPUs")
    training = sub.add_parser("train", help="Run a full recipe or the four-update smoke check")
    training.add_argument("recipe", choices=SPEC["recipes"])
    training.add_argument("--gpus", type=int, default=2)
    training.add_argument("--seed", type=int, default=SPEC["seed"])
    training.add_argument("--run-label", help="Optional label for a distinct run directory")
    training.add_argument("--checkpoint", type=Path, help="Default: shared final warmup snapshot")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--smoke", action="store_true", help="Run four joint iterations without FID")
    training.add_argument("--duration-mimg", type=float, default=SPEC["duration_mimg"],
                          help="MGM training duration in millions of images")
    training.add_argument("--tick-kimg", type=int, default=10,
                          help="Progress reporting interval in thousands of images")
    training.add_argument("--snapshot-ticks", type=int, default=50,
                          help="Snapshot and FID interval in progress ticks")
    training.add_argument("--state-dump-ticks", type=int, default=500,
                          help="Resumable state interval in progress ticks")
    evaluation = sub.add_parser("fid", help="Evaluate a snapshot using the authors' FID-50K code")
    evaluation.add_argument("--network", type=Path, required=True)
    evaluation.add_argument("--gpus", type=int, default=2)
    args = parser.parse_args()

    root = args.root.resolve()
    dataset = root / "cifar10-32x32.zip"
    warmup_dir = root / "warmup"
    warmup_snapshot = warmup_dir / f"network-snapshot-{SPEC['warmup_kimg']:06d}.pkl"
    env = {**os.environ, "DNNLIB_CACHE_DIR": str(root / "cache")}
    if getattr(args, "gpus", 1) < 1:
        parser.error("--gpus must be positive")

    if args.stage == "prepare":
        root.mkdir(parents=True, exist_ok=True)
        if not dataset.exists():
            archive = args.archive.resolve()
            require_file(archive)
            # Convert to a temporary ZIP so interrupted conversion can be retried.
            staging = dataset.with_suffix(".partial.zip")
            execute([sys.executable, "dataset_tool.py", f"--source={archive}",
                     f"--dest={staging}"], AUTHOR, env)
            staging.replace(dataset)
        require_file(dataset)
        execute([sys.executable, "-c",
                 "from train import PRESETS, FID_DETECTOR; from dnnlib.util import open_url; "
                 "print(open_url(PRESETS['cifar10']['data_stat'], return_filename=True)); "
                 "print(open_url(FID_DETECTOR, return_filename=True))"], AUTHOR, env)
        return

    require_file(dataset)
    if args.stage == "smoke-suite":
        require_file(PATCHED / "training/ot_coupling.py")
        smoke_dir = root / "smoke-suites"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="b200-2gpu-", dir=smoke_dir))
        print(f"Smoke suite output: {output}", flush=True)
        smoke_suite(dataset, output, env)
        return

    if args.stage == "warmup-benchmark":
        if args.batch_gpu < 1 or 256 % args.batch_gpu:
            parser.error("--batch-gpu must be a positive divisor of 256")
        benchmark_dir = root / "warmup-benchmarks"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"batchgpu-{args.batch_gpu}-", dir=benchmark_dir))
        warmup_timing(dataset, output, 32, args.batch_gpu, env)
        return

    if args.stage == "warmup":
        if warmup_snapshot.exists():
            print(f"Warmup already complete: {warmup_snapshot}")
            return
        command = launcher(args.gpus) + [
            "warmup_cifar.py", f"--data={dataset}", f"--outdir={warmup_dir}",
            f"--duration-kimg={SPEC['warmup_kimg']}", f"--seed={SPEC['warmup_seed']}",
        ]
        if args.batch_gpu is not None:
            command.append(f"--batch-gpu={args.batch_gpu}")
        if args.resume:
            if not any(warmup_dir.glob("warmup-state-*.pt")):
                raise ValueError(f"No resumable warmup checkpoint in {warmup_dir}")
            command.append(f"--resume={warmup_dir}")
        elif warmup_dir.exists() and any(warmup_dir.iterdir()):
            raise ValueError(f"Warmup directory is nonempty. Choose --resume: {warmup_dir}")
        execute(command, AUTHOR, env)
        require_file(warmup_snapshot)
        return

    if args.stage == "fid":
        network = args.network.resolve()
        require_file(network)
        env["PYTHONPATH"] = str(AUTHOR)
        execute(launcher(args.gpus) + [
            str(HERE / "evaluate_fid.py"), "--data", str(dataset), "--network", str(network),
        ], AUTHOR, env)
        return

    recipe = SPEC["recipes"][args.recipe]
    if SPEC["batch"] % args.gpus:
        parser.error("GPU count must divide the global batch")
    if args.smoke and args.resume:
        parser.error("--smoke and --resume cannot be combined")
    if (args.duration_mimg <= 0 or args.tick_kimg < 1 or args.snapshot_ticks < 1
            or args.state_dump_ticks < 1):
        parser.error("Duration and reporting intervals must be positive")
    if args.run_label and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_label):
        parser.error("--run-label must contain only letters, numbers, dashes or underscores")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else warmup_snapshot
    if args.checkpoint or not args.smoke:
        require_file(checkpoint)
    mode = "smoke" if args.smoke else "runs"
    label = f"-{args.run_label}" if args.run_label else ""
    output = root / mode / f"{args.recipe}{label}-seed{args.seed}"
    duration = 0.001 if args.smoke else args.duration_mimg
    checkout = PATCHED if args.smoke or recipe["checkout"] == "ot" else AUTHOR
    require_file(checkout / "train.py")
    if checkout == PATCHED:
        require_file(checkout / "training/ot_coupling.py")
    command = launcher(args.gpus) + [
        "train.py", "--preset=cifar10", f"--data={dataset}", f"--outdir={output}",
        f"--seed={args.seed}", f"--batch={SPEC['batch']}", f"--duration={duration}",
        f"--critic-steps-per-g={recipe['critic_steps']}", f"--noise={SPEC['noise']}",
        "--noise-on-generator=false", "--interpolant=linear",
        f"--tick={args.tick_kimg}", f"--snap={args.snapshot_ticks}",
        f"--dump={args.state_dump_ticks}",
    ]
    if checkout == PATCHED:
        command.append(f"--pairing={recipe['pairing']}")
        if recipe["pairing"] == "sinkhorn":
            command.extend([f"--ot-epsilon={recipe['epsilon']}",
                            f"--ot-iterations={recipe['iterations']}"])
    if args.smoke:
        command.append("--skip-fid")
    if args.smoke and not checkpoint.is_file():
        command.append("--random-init")
    else:
        command.append(f"--checkpoint={checkpoint}")
    revision = (HERE / "upstream.rev").read_text().strip()
    metadata = {"upstream_revision": revision, "checkout": checkout.name, "command": command}
    if args.resume:
        command_with_resume = command + [f"--resume={output}"]
    else:
        command_with_resume = command
    record_launch(output, metadata, args.resume)
    execute(command_with_resume, checkout, env, progress_dir=output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error

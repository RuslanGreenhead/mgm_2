"""Resumable EDM pose-denoiser warmup, with optional torchrun DDP."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from rmgm.grasp.data import sha256, write_json
from rmgm.grasp_sdf.data import SDFData
from rmgm.grasp_sdf.models import PoseDenoiser, denoising_loss
from experiments.acronym_sdf.run import evaluate
from experiments.acronym_sdf.visualize import GraspStyle, render_grasp_grid


SIGMA_MAX = 2.5


def validation_loss(model, data, repeats, batch_size, translation_weight, seed):
    """Mean denoising loss on every held-out pose with repeatable noise draws."""
    rng = torch.Generator(device=data.device).manual_seed(seed + 20000)
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for _ in range(repeats):
            for obj in data.objects:
                indices = obj["indices"]["val"]
                for chosen in indices.split(batch_size):
                    n = len(chosen)
                    if not n:
                        continue
                    sdf = obj["sdf"].expand(n, -1, -1, -1)
                    scale = obj["scale"].expand(n)
                    loss = denoising_loss(model, obj["r"][chosen], obj["p"][chosen],
                                          sdf, scale, rng, translation_weight, SIGMA_MAX)
                    total += float(loss) * n
                    count += n
    model.train()
    if count == 0:
        raise ValueError("The prepared manifest has no validation poses")
    return total / count


def rank_rng_state(rng, device):
    """Capture the random streams required to resume this rank exactly."""
    return {"data": rng.get_state(), "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng_state(state, rng, device):
    """Restore RNG bytes on CPU even when torch.load mapped the checkpoint to CUDA."""
    rng.set_state(state["data"].cpu())
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def save_checkpoint(path, model, optimizer, args, manifest_hash, step, best_loss,
                    best_step, plateau_loss, stale_evaluations, rank_states):
    """Write a joint-training-compatible denoiser and full warmup resume state."""
    state = model.state_dict()
    payload = {"method": "mgm", "step": step, "steps": step,
               "denoiser": state, "model": state, "optimizer": optimizer.state_dict(),
               "rank_states": rank_states, "manifest_sha256": manifest_hash,
               "sigma_max": SIGMA_MAX, "best_val_loss": best_loss,
               "best_step": best_step, "plateau_loss": plateau_loss,
               "stale_evaluations": stale_evaluations,
               "config": {"width": args.width, "batch_per_rank": args.batch_per_rank,
                          "lr": args.lr, "translation_weight": args.translation_weight,
                          "seed": args.seed, "world_size": args.world_size,
                          "val_repeats": args.val_repeats, "eval_batch": args.eval_batch,
                          "val_every": args.val_every, "snapshot_every": args.snapshot_every,
                          "min_improvement": args.min_improvement, "patience": args.patience}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def monitor_snapshot(args, checkpoint, step):
    """Score one saved denoiser as a generator and draw fixed validation views."""
    folder = Path(args.out) / "snapshots" / f"step_{step:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    report = evaluate(argparse.Namespace(
        checkpoint=str(checkpoint), manifest=args.manifest, out=str(folder / "val_metrics.json"),
        split="val", samples=args.eval_samples, collision_samples=args.collision_samples,
        official_gripper=args.official_gripper, steps=1, seed=args.eval_seed, device="cpu"))
    figures = {}
    available = {obj["id"].split("_")[0].lower()
                 for obj in json.loads(Path(args.manifest).read_text())["objects"]}
    for object_name, azimuth in (("mug", -20.0), ("table", -58.0)):
        if object_name not in available:
            continue
        target = folder / f"{object_name}_reference_vs_generated.png"
        render_grasp_grid(args.manifest, None, object_name, target,
                          draws=args.figure_draws, seed=args.eval_seed,
                          style=GraspStyle(azimuth=azimuth), checkpoint=checkpoint)
        figures[object_name] = str(target)
    return {"metrics": report["metrics"], "figures": figures}


def fit(args):
    """Train on independent per-rank pose draws and synchronize gradients with DDP."""
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "auto":
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        return _fit(args, rank, device)
    finally:
        if args.world_size > 1:
            dist.destroy_process_group()


def _fit(args, rank, device):
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank)
    rng = torch.Generator(device=device).manual_seed(args.seed + 10000 + rank)
    data = SDFData(args.manifest, device)
    manifest_hash = sha256(args.manifest)
    raw_model = PoseDenoiser(args.width).to(device)
    model = (DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == "cuda" else None)
             if args.world_size > 1 else raw_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    best = output / "denoiser_best.pt"
    history = output / "history.jsonl"
    step, best_loss, best_step, plateau_loss, stale = 0, float("inf"), 0, float("inf"), 0
    if args.resume:
        saved = torch.load(latest, map_location=device, weights_only=False)
        expected = {"width": args.width, "batch_per_rank": args.batch_per_rank,
                    "lr": args.lr, "translation_weight": args.translation_weight,
                    "seed": args.seed, "world_size": args.world_size,
                    "val_repeats": args.val_repeats, "eval_batch": args.eval_batch,
                    "val_every": args.val_every, "snapshot_every": args.snapshot_every,
                    "min_improvement": args.min_improvement, "patience": args.patience}
        if saved["manifest_sha256"] != manifest_hash or saved["config"] != expected:
            raise ValueError("Warmup resume data or configuration changed")
        raw_model.load_state_dict(saved["denoiser"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng_state(saved["rank_states"][rank], rng, device)
        step, best_loss = saved["step"], saved["best_val_loss"]
        best_step, plateau_loss = saved["best_step"], saved["plateau_loss"]
        stale = saved["stale_evaluations"]
        if rank == 0 and history.exists():
            kept = [line for line in history.read_text().splitlines()
                    if json.loads(line)["step"] <= step]
            history.write_text("\n".join(kept) + ("\n" if kept else ""))
    elif latest.exists() or best.exists():
        raise FileExistsError(f"Warmup already exists in {output}; use --resume")
    loss_sum, loss_count = 0.0, 0
    interval_start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(step + 1, args.max_steps + 1):
        _, rotation, translation, sdf, scale = data.batch(args.batch_per_rank, rng)
        loss = denoising_loss(model, rotation, translation, sdf, scale, rng,
                              args.translation_weight, SIGMA_MAX)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach())
        loss_count += 1
        if step % args.val_every and step != args.max_steps:
            continue
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = torch.tensor(perf_counter() - interval_start, device=device)
        peak_memory = torch.tensor(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            device=device, dtype=torch.float64)
        totals = torch.tensor([loss_sum, loss_count], device=device, dtype=torch.float64)
        if args.world_size > 1:
            dist.all_reduce(totals)
            dist.all_reduce(train_seconds, op=dist.ReduceOp.MAX)
            dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
        train_loss = (totals[0] / totals[1]).item()
        train_updates = loss_count
        loss_sum, loss_count = 0.0, 0
        event = None
        if rank == 0:
            validation_start = perf_counter()
            val_loss = validation_loss(raw_model, data, args.val_repeats,
                                       args.eval_batch, args.translation_weight, args.seed)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            validation_seconds = perf_counter() - validation_start
            improved = val_loss < best_loss
            if improved:
                best_loss, best_step = val_loss, step
            progress = val_loss < plateau_loss * (1 - args.min_improvement)
            if progress:
                plateau_loss, stale = val_loss, 0
            else:
                stale += 1
            stop = step >= args.min_steps and stale >= args.patience
            snapshot = step % args.snapshot_every == 0 or step == args.max_steps or stop
            event = {"step": step, "train_loss": train_loss, "val_denoising_loss": val_loss,
                     "train_updates": train_updates, "train_seconds": train_seconds.item(),
                     "seconds_per_update": train_seconds.item() / train_updates,
                     "validation_seconds": validation_seconds,
                     "peak_gpu_allocated_gib": peak_memory.item() / 1024**3,
                     "best_val_loss": best_loss, "best_step": best_step,
                     "stale_evaluations": stale, "improved": improved, "progress": progress,
                     "snapshot": snapshot,
                     "stop": stop}
        if args.world_size > 1:
            shared = [event]
            dist.broadcast_object_list(shared, src=0)
            event = shared[0]
        local_state = rank_rng_state(rng, device)
        rank_states = [None] * args.world_size
        if args.world_size > 1:
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states[0] = local_state
        if rank == 0:
            save_checkpoint(latest, raw_model, optimizer, args, manifest_hash, step,
                            best_loss, best_step, plateau_loss, stale, rank_states)
            if event["improved"]:
                save_checkpoint(best, raw_model, optimizer, args, manifest_hash, step,
                                best_loss, best_step, plateau_loss, stale, rank_states)
            if event["snapshot"]:
                checkpoint = output / f"step_{step:07d}.pt"
                save_checkpoint(checkpoint, raw_model, optimizer, args, manifest_hash, step,
                                best_loss, best_step, plateau_loss, stale, rank_states)
                monitor_start = perf_counter()
                event.update(monitor_snapshot(args, checkpoint, step))
                event["monitor_seconds"] = perf_counter() - monitor_start
        if rank == 0:
            with history.open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            write_json(output / "status.json", {"step": step, "best_step": best_step,
                                                "best_val_loss": best_loss,
                                                "stopped_on_plateau": event["stop"]})
            print(json.dumps({k: event[k] for k in ("step", "train_loss", "val_denoising_loss",
                                                      "seconds_per_update", "validation_seconds",
                                                      "peak_gpu_allocated_gib", "best_step",
                                                      "snapshot", "stop")}), flush=True)
        if args.world_size > 1:
            dist.barrier()
        if event["stop"]:
            break
        interval_start = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    return best if rank == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--official-gripper", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch-per-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--translation-weight", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--min-steps", type=int, default=5000)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--val-repeats", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--collision-samples", type=int, default=100)
    parser.add_argument("--figure-draws", type=int, default=48)
    parser.add_argument("--eval-seed", type=int, default=96231)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    counts = (args.width, args.batch_per_rank, args.max_steps, args.min_steps, args.val_every,
              args.snapshot_every, args.patience, args.val_repeats, args.eval_batch,
              args.eval_samples, args.collision_samples, args.figure_draws)
    if min(counts) < 1 or args.eval_samples < 2 or args.max_steps < args.min_steps or \
            args.snapshot_every % args.val_every or args.lr <= 0 or \
            args.translation_weight <= 0 or not 0 <= args.min_improvement < 1:
        parser.error("Use positive sizes, >=2 evaluation samples, max_steps >= min_steps, "
                     "snapshot_every divisible by val_every, and min improvement in [0,1)")
    if not Path(args.official_gripper).is_file():
        parser.error(f"Official Franka collision mesh is missing: {args.official_gripper}")
    fit(args)


if __name__ == "__main__":
    main()

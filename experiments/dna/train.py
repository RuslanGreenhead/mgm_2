"""Train, resume, and evaluate conditional promoter R-MGM on any PyTorch device."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from rmgm.dna.data import PromoterArrays, verify_prepared
from rmgm.dna.evaluation import KGDMSeiMetric, kmer_counts, kmer_pearson, one_hot_with_unknown
from rmgm.dna.method import PromoterRMGM


ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    if config["seed"] < 0 or config["batch_size"] < 1:
        raise ValueError("Invalid seed or batch size")
    if float(config.get("critic_noise_angle", 0.0)) < 0:
        raise ValueError("critic_noise_angle must be nonnegative")
    return config


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_commit() -> str | None:
    # Batch nodes may lack the Git executable; the submit shell can export the
    # resolved commit so run.json still records the code version.
    submitted_commit = os.environ.get("RMGM_GIT_COMMIT")
    if submitted_commit:
        return submitted_commit
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def make_loader(directory: Path, split: str, config: dict, epoch: int = 0) -> DataLoader:
    shift = int(config.get("train_shift", 10)) if split == "train" else 0
    dataset = PromoterArrays(directory, split, shift, int(config["seed"]))
    dataset.set_epoch(epoch)
    shuffle_rng = torch.Generator().manual_seed(int(config["seed"]) + epoch * 1009)
    return DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=split == "train",
                      num_workers=int(config.get("num_workers", 0)), pin_memory=False,
                      drop_last=split == "train", generator=shuffle_rng)


def evaluate(model: PromoterRMGM, loader: DataLoader, rng: torch.Generator,
             sei: KGDMSeiMetric | None = None, max_examples: int | None = None,
             sei_batch_size: int = 1) -> dict:
    if max_examples is not None and max_examples < 1:
        raise ValueError("max_examples must be positive")
    if sei_batch_size < 1:
        raise ValueError("sei_batch_size must be positive")
    true_counts = np.zeros(4096, dtype=np.int64)
    generated_counts = np.zeros(4096, dtype=np.int64)
    sei_sum = 0.0
    examples = 0
    for labels, signal in loader:
        if max_examples is not None:
            remaining = max_examples - examples
            if remaining <= 0:
                break
            labels, signal = labels[:remaining], signal[:remaining]
        generated = model.sample(signal, rng).square().argmax(dim=-1)
        true_counts += kmer_counts(labels.numpy())
        generated_counts += kmer_counts(generated.cpu().numpy())
        if sei is not None:
            predicted = one_hot_with_unknown(generated)
            reference = one_hot_with_unknown(labels)
            # Sei's 4096-base CNN is much larger than the generator. Score it
            # in small batches while keeping generation's configured batch size.
            for start in range(0, len(labels), sei_batch_size):
                stop = start + sei_batch_size
                errors = sei.squared_error(predicted[start:stop].to(model.device),
                                           reference[start:stop].to(model.device))
                sei_sum += float(errors.sum())
        examples += len(labels)
    result = {"examples": examples, "kmer_pearson": kmer_pearson(true_counts, generated_counts)}
    if sei is not None:
        result["sei_h3k4me3_mse"] = sei_sum / examples
    return result


def save_checkpoint(path: Path, model: PromoterRMGM, epoch: int, next_batch: int, config: dict,
                    rng: torch.Generator, best_score: float,
                    rank_rng: list[torch.Tensor] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    torch.save({"method": model.state_dict(), "epoch": epoch, "next_batch": next_batch, "config": config,
                "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
                "best_score": best_score, "rank_rng": rank_rng}, staging)
    os.replace(staging, path)


def best_kmer_from_history(path: Path) -> float:
    """Recover the validation-only 6-mer selection threshold across Slurm stages."""
    if not path.exists():
        return float("-inf")
    best = float("-inf")
    with path.open() as history:
        for line in history:
            if line.strip():
                event = json.loads(line)
                if event.get("split") == "valid":
                    best = max(best, float(event["kmer_pearson"]))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dna/rmgm.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/promoters_rmf10")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/dna/default")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, help="Override the configured seed for repeated runs")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument("--generator-init", type=Path,
                                help="Generator-only warmup checkpoint")
    initialization.add_argument("--denoiser-init", type=Path,
                                help="Gaussian denoising checkpoint for generator and critic")
    initialization.add_argument("--edm-denoiser-init", type=Path,
                                help="Noise-conditioned EDM checkpoint for generator and critic")
    parser.add_argument("--max-steps", type=int, help="Short local smoke run")
    parser.add_argument("--max-valid-examples", type=int,
                        help="Limit validation examples for a smoke run only")
    parser.add_argument("--eval-sei", action="store_true")
    parser.add_argument("--sei-data-dir", type=Path,
                        help="Directory containing best.sei.model.pth.tar and target.sei.names")
    parser.add_argument("--test", action="store_true", help="Evaluate the selected checkpoint on chr8/9")
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = choose_device(args.device)
    if world_size == 1:
        run(args, device, rank=0, world_size=1)
        return
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        parser.error("Distributed training supports CUDA and CPU")
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, rank=dist.get_rank(), world_size=world_size)
    finally:
        dist.destroy_process_group()


def run(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    config = load_config(args.config)
    if config["batch_size"] % world_size:
        raise ValueError("Global batch size must be divisible by the number of ranks")
    local_batch = config["batch_size"] // world_size
    primary = rank == 0
    if args.seed is not None:
        config["seed"] = args.seed
    if args.sei_data_dir is not None:
        config["sei_data_dir"] = str(args.sei_data_dir.resolve())
    if args.edm_denoiser_init:
        config["generator_type"] = "edm"
    seed_all(int(config["seed"]))
    rng = torch.Generator(device=device).manual_seed(int(config["seed"]) + 1000 + rank)
    model = PromoterRMGM(config, device)
    warmup_path = args.edm_denoiser_init or args.denoiser_init or args.generator_init
    if warmup_path:
        warmup = torch.load(warmup_path, map_location=device, weights_only=True)
        for key, default in (("seed", 0), ("width", 256), ("blocks", 20), ("train_shift", 10)):
            if warmup["config"].get(key, default) != config.get(key, default):
                raise ValueError(f"Generator warmup configuration changed: {key}")
        if args.edm_denoiser_init:
            if warmup.get("corruption") != "edm":
                raise ValueError("--edm-denoiser-init requires an EDM checkpoint")
            for key in ("edm_sigma_data", "edm_sigma_init"):
                if float(warmup[key]) != float(config[key]):
                    raise ValueError(f"EDM warmup configuration changed: {key}")
            model.initialize_from_edm(warmup["generator"])
            config["edm_denoiser_init"] = str(warmup_path.resolve())
            config["edm_denoiser_steps"] = int(warmup["steps"])
        elif args.denoiser_init:
            if warmup.get("corruption") != "gaussian":
                raise ValueError("--denoiser-init requires a checkpoint from --mode gaussian")
            model.initialize_from_denoiser(warmup["generator"])
            config["denoiser_init"] = str(warmup_path.resolve())
            config["denoiser_steps"] = int(warmup["steps"])
        else:
            model.generator.load_state_dict(warmup["generator"])
            model.ema.load_state_dict(warmup["generator"])
            config["generator_warmup_steps"] = int(warmup["steps"])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = verify_prepared(args.data)
    start_epoch, start_batch, best_score = 0, 0, float("-inf")
    best_kmer_score = best_kmer_from_history(args.output / "history.jsonl") if args.resume else float("-inf")
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if float(state["config"].get("critic_noise_angle", 0.0)) != float(config.get("critic_noise_angle", 0.0)):
            raise ValueError("Cannot resume with a different critic_noise_angle")
        for key in ("seed", "batch_size", "width", "critic_width", "blocks", "train_shift",
                    "generator_type", "edm_sigma_data", "edm_sigma_init"):
            if state["config"].get(key) != config.get(key):
                raise ValueError(f"Resume configuration changed: {key}")
        model.load_state_dict(state["method"])
        for key in ("denoiser_init", "denoiser_steps", "edm_denoiser_init", "edm_denoiser_steps"):
            if key in state["config"]:
                config[key] = state["config"][key]
        start_epoch = state["epoch"]
        start_batch = state.get("next_batch", 0)
        best_score = state["best_score"]
        # map_location=device also moves RNG byte tensors to CUDA, but both
        # Generator.set_state and torch.set_rng_state require CPU byte tensors.
        rank_rng = state.get("rank_rng")
        if (len(rank_rng) if rank_rng is not None else 1) != world_size:
            raise ValueError("Resume requires the same number of training ranks as the checkpoint")
        rng.set_state((state["rng"] if rank_rng is None else rank_rng[rank]).cpu())
        torch.set_rng_state(state["torch_rng"].cpu())
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
    if world_size > 1:
        model.enable_ddp()

    def checkpoint(name: str, epoch: int, next_batch: int) -> None:
        rank_rng = None
        if world_size > 1:
            rank_rng = [None] * world_size if primary else None
            dist.gather_object(rng.get_state(), rank_rng, dst=0)
        if primary:
            save_checkpoint(args.output / name, model, epoch, next_batch, config, rng,
                            best_score, rank_rng)

    metadata = {
        "config": config,
        "generator_init": str(args.generator_init) if args.generator_init else None,
        "denoiser_init": config.get("denoiser_init"),
        "edm_denoiser_init": config.get("edm_denoiser_init"),
        "max_valid_examples": args.max_valid_examples,
        "data_manifest": manifest,
        "git_commit": git_commit(),
        "device": str(device),
        "world_size": world_size,
        "batch_size_per_rank": local_batch,
    }
    if primary:
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        valid_loader = make_loader(args.data, "valid", {**config, "batch_size": local_batch})
    sei = None
    if primary and args.eval_sei:
        sei = KGDMSeiMetric(Path(config["sei_data_dir"]), ROOT / "external/kgdm-author/dna")
    history_file = (args.output / "history.jsonl").open("a") if primary else nullcontext()
    with history_file as history:
        if primary and (args.denoiser_init or args.edm_denoiser_init):
            initial_rng = torch.Generator(device=device).manual_seed(int(config["seed"]) + 2000)
            metrics = evaluate(model, valid_loader, initial_rng, sei,
                               max_examples=args.max_valid_examples,
                               sei_batch_size=int(config.get("sei_batch_size", 1)))
            # Use a distinct split label so plots and checkpoint selection keep
            # interpreting the usual zero-based validation epochs as before.
            event = {"epoch": 0, "step": 0, "split": "valid_initial", **metrics}
            history.write(json.dumps(event) + "\n")
            history.flush()
            print(event, flush=True)
        if world_size > 1:
            dist.barrier()
        started = time.monotonic()
        for epoch in range(start_epoch, int(config["epochs"])):
            train_loader = make_loader(args.data, "train", config, epoch)
            for batch_index, (labels, signal) in enumerate(train_loader):
                if epoch == start_epoch and batch_index < start_batch:
                    continue
                # Every rank sees the same shuffled global batch and trains on
                # its own disjoint slice, preserving the original epoch size.
                batch_slice = slice(rank * local_batch, (rank + 1) * local_batch)
                result = model.update(labels[batch_slice], signal[batch_slice], rng)
                if primary and model.iteration % int(config.get("log_every", 50)) == 0:
                    event = {"epoch": epoch, "step": model.iteration, "seconds": time.monotonic() - started, **result}
                    history.write(json.dumps(event) + "\n")
                    history.flush()
                    print(event, flush=True)
                if model.iteration % int(config.get("checkpoint_every_steps", 1000)) == 0:
                    checkpoint("last.pt", epoch, batch_index + 1)
                if args.max_steps and model.iteration >= args.max_steps:
                    break
            # The holdout is consulted for checkpoint selection; test remains sealed.
            selected_names = []
            if primary and (epoch % int(config.get("eval_every_epochs", 1)) == 0 or args.max_steps):
                metrics = evaluate(model, valid_loader, rng, sei,
                                   max_examples=args.max_valid_examples,
                                   sei_batch_size=int(config.get("sei_batch_size", 1)))
                event = {"epoch": epoch, "step": model.iteration, "split": "valid", **metrics}
                history.write(json.dumps(event) + "\n")
                history.flush()
                print(event, flush=True)
                score = -metrics["sei_h3k4me3_mse"] if sei else metrics["kmer_pearson"]
                if score > best_score:
                    best_score = score
                    selected_names.append("best.pt")
                if metrics["kmer_pearson"] > best_kmer_score:
                    best_kmer_score = metrics["kmer_pearson"]
                    selected_names.append("best_kmer.pt")
            if world_size > 1:
                selection = [selected_names]
                dist.broadcast_object_list(selection, src=0)
                selected_names = selection[0]
            for name in [*selected_names, "last.pt"]:
                checkpoint(name, epoch + 1, 0)
            if args.max_steps and model.iteration >= args.max_steps:
                break
    if primary and args.test:
        selected = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["method"])
        test_rng = torch.Generator(device=device).manual_seed(int(config["seed"]) + 2000)
        metrics = evaluate(model, make_loader(args.data, "test", config), test_rng, sei,
                           sei_batch_size=int(config.get("sei_batch_size", 1)))
        (args.output / "test.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print({"split": "test", **metrics})


if __name__ == "__main__":
    main()

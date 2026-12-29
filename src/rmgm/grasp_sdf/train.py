"""Matched SDF grasp training: native RMF-MT and manifold R-MGM/RFM."""

import copy
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from rmgm.grasp.geometry import inner, path, prior, step, vee
from rmgm.grasp.noise import perturb_critic_observation
from rmgm.grasp.ot import paired_targets
from rmgm.grasp.data import sha256, write_json
from .data import SDFData, author_imports
from .models import (DirectPoseCritic, PoseDenoiser, denoising_loss,
                     draw_mgm, make_mgm_model, predict_mgm_critic)


def save_training_checkpoint(path, payload):
    """Replace a resumable checkpoint only after the new file is complete."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def keep_checkpoint(source, destination):
    """Preserve the model and optimizer state at one validation step."""
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def monitor_checkpoint(args, checkpoint, iteration, make_figures):
    """Evaluate fixed validation draws and optionally render both objects."""
    from experiments.acronym_sdf.run import evaluate
    from experiments.acronym_sdf.visualize import GraspStyle, render_grasp_grid

    folder = Path(args.out) / "snapshots" / f"step_{iteration:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    report = evaluate(argparse.Namespace(
        checkpoint=str(checkpoint), manifest=args.manifest,
        out=str(folder / "val_metrics.json"), split="val", samples=args.eval_samples,
        collision_samples=args.collision_samples, official_gripper=args.official_gripper,
        steps=1, seed=args.eval_seed, device="cpu"))
    if not report["metrics"]:
        raise ValueError("No held-out poses were available for joint-training validation")
    score = float(np.mean([item["mmd2_unbiased_four_kernel"] for item in report["metrics"]]))
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite validation MMD")
    figures = {}
    if make_figures:
        available = {obj["id"].split("_")[0].lower()
                     for obj in json.loads(Path(args.manifest).read_text())["objects"]}
        for name, azimuth in (("mug", -20.0), ("table", -58.0)):
            if name not in available:
                continue
            target = folder / f"{name}_reference_vs_generated.png"
            render_grasp_grid(args.manifest, None, name, target,
                              draws=args.figure_draws, seed=args.eval_seed,
                              style=GraspStyle(azimuth=azimuth), checkpoint=checkpoint)
            figures[name] = str(target)
    return {"val_mmd2_mean": score, "metrics": report["metrics"], "figures": figures}


def native_model(width, batch):
    """Build the released RMF-MT Lightning model with its original loss."""
    author_imports()
    from src.core.config import DataConfig, ExperimentConfig, MLPModelConfig, TrainingConfig
    from src.models.lightning import Lightning
    torch.set_default_dtype(torch.float32)
    config = ExperimentConfig(DataConfig("unused", [], batch_size=batch),
                              MLPModelConfig(input_dim=12, output_dim=12, hidden_dim=width),
                              TrainingConfig())
    config.training.method = "pcgrad"  # Released multi-task RMF-MT objective.
    return Lightning(config)


def native_field(model, rotation, translation, sdf, scale, start, end):
    """Call the author's 9+3 output and convert rotation tangent to body coordinates."""
    angular, linear = model.model(rotation, translation, sdf, start, end, scale)
    return torch.cat((vee(rotation.transpose(-1, -2) @ angular), linear), -1)


def rfm_loss(model, batch, rng, translation_weight):
    _, r1, p1, sdf, scale = batch
    r0, p0 = prior(len(r1), rng, r1.device)
    t = torch.rand(len(r1), 1, device=r1.device, dtype=r1.dtype, generator=rng)
    rt, pt, target = path(r0, p0, r1, p1, t)
    pred = native_field(model, rt, pt, sdf, scale, t, t)
    return inner(pred - target, pred - target, translation_weight).mean() / 6


def mgm_loss(model, critic, batch, rng, critic_update, pairing, translation_weight,
             critic_noise, ot_epsilon, method="mgm"):
    ids, r1, p1, sdf, scale = batch
    if critic_update:
        with torch.no_grad():
            r0, p0 = draw_mgm(method, model, sdf, scale, rng)
    else:
        r0, p0 = draw_mgm(method, model, sdf, scale, rng)
    r1, p1 = paired_targets(ids, r0, p0, r1, p1, pairing, rng,
                            translation_weight, ot_epsilon, 2000, 1e-3)
    folded = 0.5 * torch.rand(len(r1), 1, device=r1.device, dtype=r1.dtype, generator=rng)
    flip = torch.rand(len(r1), 1, device=r1.device, dtype=r1.dtype, generator=rng) < 0.5
    time = torch.where(flip, 1 - folded, folded)
    rt, pt, target = path(r0, p0, r1, p1, time)
    if critic_update:
        rt, pt, target = perturb_critic_observation(rt, pt, target, folded, rng, critic_noise)
    pred = predict_mgm_critic(method, critic, rt, pt, folded, sdf, scale)
    if critic_update:
        return inner(pred - target, pred - target, translation_weight).mean() / 6
    return (2 * inner(pred, target, translation_weight) - inner(pred, pred, translation_weight)).mean() / 6


def fit(args):
    """Train from an explicit prepared SDF manifest; save each stage."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if args.method != "mgm_matched_prior":
            raise ValueError("This DDP pilot supports only mgm_matched_prior")
        if str(args.device).startswith("cuda"):
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
            dist.init_process_group("nccl", device_id=torch.device(args.device))
        else:
            dist.init_process_group("gloo")
    args.world_size = world_size
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    data = SDFData(args.manifest, args.device)
    rng = torch.Generator(device=args.device).manual_seed(args.seed + 10000 + rank)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    is_mgm = args.method.startswith("mgm")
    direct_mgm = args.method == "mgm_matched_prior"
    model = make_mgm_model(args.method, args.width).to(args.device) if is_mgm else native_model(args.width, args.batch).to(args.device)
    if args.method == "rmf_mt_native":
        model.double()  # The released geomstats SO(3) path uses float64.
        torch.set_default_dtype(torch.float64)
    critic = None
    if is_mgm:
        # The direct variant has no denoising stage and an independent field critic.
        if direct_mgm:
            if args.denoiser_init or args.warmup_only or args.denoiser_steps != 0:
                raise ValueError("Matched-prior R-MGM requires no denoiser initialization or steps")
        elif args.resume:
            pass  # The exact model, critic, optimizers, and RNG are restored below.
        elif args.denoiser_init:
            initial = torch.load(args.denoiser_init, map_location=args.device, weights_only=False)
            if initial["sigma_max"] != 2.5 or initial["manifest_sha256"] != sha256(args.manifest):
                raise ValueError("Denoiser checkpoint uses another noise maximum or dataset")
            model.load_state_dict(initial["denoiser"])
        else:
            warmup = torch.optim.Adam(model.parameters(), lr=args.lr)
            for _ in range(args.denoiser_steps):
                batch = data.batch(args.batch, rng)
                _, rotation, translation, sdf, scale = batch
                loss = denoising_loss(model, rotation, translation, sdf, scale, rng,
                                      args.translation_weight, 2.5)
                warmup.zero_grad(set_to_none=True)
                loss.backward()
                warmup.step()
            torch.save({"denoiser": model.state_dict(), "steps": args.denoiser_steps,
                        "sigma_max": 2.5, "manifest_sha256": sha256(args.manifest)}, output / "denoiser.pt")
        if args.warmup_only:
            return output / "denoiser.pt"
        critic = DirectPoseCritic(args.width).to(args.device) if direct_mgm else copy.deepcopy(model)
        if distributed:
            device_ids = [local_rank] if str(args.device).startswith("cuda") else None
            model = DistributedDataParallel(model, device_ids=device_ids)
            critic = DistributedDataParallel(critic, device_ids=device_ids)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
        pairing = {"mgm": "independent", "mgm_matched_prior": "independent", "mgm_ot_exact": "exact",
                   "mgm_ot_sinkhorn": "sinkhorn"}[args.method]
        warmup_critic_loss = 0.0
        if not args.resume:
            for warmup_step in range(1, args.critic_warmup + 1):
                batch = data.batch(args.batch, rng)
                loss = mgm_loss(model, critic, batch, rng, True, pairing,
                                args.translation_weight, args.critic_noise, args.ot_epsilon, args.method)
                critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                critic_opt.step()
                critic_value = float(loss.detach())
                if not np.isfinite(critic_value):
                    raise FloatingPointError("Non-finite critic warmup loss")
                warmup_critic_loss += critic_value
                if args.monitor and (warmup_step % 100 == 0 or warmup_step == args.critic_warmup):
                    mean = torch.tensor(warmup_critic_loss / warmup_step, device=args.device)
                    if distributed:
                        dist.all_reduce(mean)
                        mean /= world_size
                    if rank == 0:
                        print(json.dumps({"phase": "critic_warmup", "step": warmup_step,
                                          "critic_loss_mean": float(mean)}), flush=True)
    if args.method == "rmf_mt_native":
        # Match the released Lightning optimizer and one-cycle schedule.
        from src.models.pcgrad import PCGrad
        settings = model.config.training
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                      betas=settings.adamw_betas, eps=settings.epsilon,
                                      weight_decay=settings.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=settings.learning_rate, total_steps=args.iterations,
            pct_start=settings.warmup_ratio, anneal_strategy="linear",
            div_factor=3.0, final_div_factor=float("inf"))
        pcgrad = PCGrad(optimizer)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = None
        pcgrad = None
    start = 0
    checkpoint_path = output / "last.pt"
    latest_alias = output / "latest.pt"
    history = output / "history.jsonl"
    best_score, best_step = float("inf"), None
    if args.resume:
        saved = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        if saved["method"] != args.method or saved["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("Resume method or dataset mismatch")
        if saved["config"].get("world_size", 1) != world_size:
            raise ValueError("Resume requires the original number of workers")
        for key in ("seed", "width", "batch", "lr", "translation_weight", "critic_warmup", "critic_steps",
                    "critic_noise", "ot_epsilon"):
            if saved["config"][key] != getattr(args, key):
                raise ValueError(f"Resume configuration changed: {key}")
        if args.iterations < saved["step"]:
            raise ValueError("Requested iteration limit precedes the saved checkpoint")
        if scheduler and saved["config"]["iterations"] != args.iterations:
            raise ValueError("The native RMF-MT learning-rate schedule requires the original iteration limit")
        (model.module if distributed else model).load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler:
            scheduler.load_state_dict(saved["scheduler"])
        if critic:
            (critic.module if distributed else critic).load_state_dict(saved["critic"])
            critic_opt.load_state_dict(saved["critic_optimizer"])
        rank_state = saved["rank_states"][rank] if distributed else saved
        rng.set_state(rank_state["rng"].cpu())
        torch.set_rng_state(rank_state["torch_rng"].cpu())
        np.random.set_state(rank_state["numpy_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(rank_state["cuda_rng"].cpu(), args.device)
        start = saved["step"]
        if rank == 0 and history.exists():
            kept = [line for line in history.read_text().splitlines()
                    if json.loads(line)["step"] <= start]
            history.write_text("\n".join(kept) + ("\n" if kept else ""))
            for line in kept:
                event = json.loads(line)
                score = event.get("val_mmd2_mean")
                if score is not None and score < best_score:
                    best_score, best_step = score, event["step"]
    elif checkpoint_path.exists():
        raise FileExistsError(f"Run exists; use --resume: {checkpoint_path}")
    if rank == 0 and not latest_alias.exists() and not latest_alias.is_symlink():
        latest_alias.symlink_to(checkpoint_path.name)

    def record(iteration, generator_loss, critic_loss, generator_updates, critic_updates, train_seconds):
        nonlocal best_score, best_step
        if distributed:
            values = torch.tensor([generator_loss or 0.0, critic_loss or 0.0],
                                  device=args.device)
            dist.all_reduce(values)
            generator_loss = float(values[0] / world_size) if generator_loss is not None else None
            critic_loss = float(values[1] / world_size) if critic_loss is not None else None
        rank_state = {"rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                      "numpy_rng": np.random.get_state(),
                      "cuda_rng": torch.cuda.get_rng_state(args.device)
                      if str(args.device).startswith("cuda") else None}
        rank_states = None
        if distributed:
            rank_states = [None] * world_size
            dist.all_gather_object(rank_states, rank_state)
        if rank != 0:
            dist.barrier(device_ids=[local_rank] if str(args.device).startswith("cuda") else None)
            return
        checkpoint = {"method": args.method, "step": iteration, "model": model.state_dict(),
                      "critic": critic.state_dict() if critic else None,
                      "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict() if scheduler else None,
                      "critic_optimizer": critic_opt.state_dict() if critic else None,
                      "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                      "numpy_rng": np.random.get_state(),
                      "cuda_rng": torch.cuda.get_rng_state(args.device)
                      if str(args.device).startswith("cuda") else None,
                      "config": vars(args), "manifest_sha256": sha256(args.manifest)}
        checkpoint.update(rank_state)
        if distributed:
            checkpoint["model"] = model.module.state_dict()
            checkpoint["critic"] = critic.module.state_dict()
            checkpoint["rank_states"] = rank_states
        save_training_checkpoint(checkpoint_path, checkpoint)
        permanent = args.monitor and (iteration == 0 or
                                      iteration % args.snapshot_every == 0 or
                                      iteration == args.iterations)
        selected = output / f"step_{iteration:07d}.pt" if permanent else checkpoint_path
        if permanent:
            keep_checkpoint(checkpoint_path, selected)
        event = {"step": iteration, "generator_loss": generator_loss,
                 "critic_loss": critic_loss, "generator_updates": generator_updates,
                 "critic_updates": critic_updates, "train_seconds": train_seconds}
        validate = args.monitor and (iteration == 0 or iteration % args.val_every == 0 or
                                     iteration == args.iterations)
        if validate:
            started = time.perf_counter()
            event.update(monitor_checkpoint(args, selected, iteration, permanent))
            event["monitor_seconds"] = time.perf_counter() - started
            if event["val_mmd2_mean"] < best_score:
                best_score, best_step = event["val_mmd2_mean"], iteration
                keep_checkpoint(checkpoint_path, output / "best_val_mmd.pt")
        event["best_val_mmd2"] = best_score if np.isfinite(best_score) else None
        event["best_step"] = best_step
        with history.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        write_json(output / "status.json", {"step": iteration, "method": args.method,
                                             "native_author_pipeline": args.method == "rmf_mt_native",
                                             "generator_loss": generator_loss,
                                             "critic_loss": critic_loss,
                                             "best_val_mmd2": event["best_val_mmd2"],
                                             "best_step": best_step})
        print(json.dumps({key: event[key] for key in
                          ("step", "generator_loss", "critic_loss", "val_mmd2_mean",
                           "best_step") if key in event}), flush=True)
        # CPU evaluation constructs models; keep the training RNG streams untouched.
        rng.set_state(checkpoint["rng"].cpu())
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        np.random.set_state(checkpoint["numpy_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), args.device)
        if distributed:
            dist.barrier(device_ids=[local_rank] if str(args.device).startswith("cuda") else None)

    if args.monitor and not args.resume and is_mgm:
        record(0, None, warmup_critic_loss / args.critic_warmup,
               0, args.critic_warmup, 0.0)
    generator_sum = critic_sum = 0.0
    generator_count = critic_count = 0
    interval_start = time.perf_counter()
    for iteration in range(start + 1, args.iterations + 1):
        if is_mgm:
            for _ in range(args.critic_steps):
                loss_c = mgm_loss(model, critic, data.batch(args.batch, rng), rng, True,
                                  pairing, args.translation_weight, args.critic_noise, args.ot_epsilon, args.method)
                critic_opt.zero_grad(set_to_none=True)
                loss_c.backward()
                critic_opt.step()
                critic_value = float(loss_c.detach())
                if not np.isfinite(critic_value):
                    raise FloatingPointError("Non-finite critic loss")
                critic_sum += critic_value
                critic_count += 1
            critic.requires_grad_(False)
            loss = mgm_loss(model, critic, data.batch(args.batch, rng), rng, False,
                            pairing, args.translation_weight, args.critic_noise, args.ot_epsilon, args.method)
        elif args.method == "rfm":
            loss = rfm_loss(model, data.batch(args.batch, rng), rng, args.translation_weight)
        else:
            ids, rotation, translation, sdf, scale = data.batch(args.batch, rng)
            rotation, translation, sdf, scale = (x.double() for x in (rotation, translation, sdf, scale))
            paths = tuple(data.objects[i]["id"] for i in ids.tolist())
            loss_a, loss_b, _ = model.compute_loss_pc(rotation, translation, sdf, paths, scale)
            loss = loss_a + loss_b
        optimizer.zero_grad(set_to_none=True)
        if pcgrad:
            pcgrad.pc_backward([loss_a, loss_b])
        else:
            loss.backward()
        if args.method == "rmf_mt_native":
            torch.nn.utils.clip_grad_norm_(model.parameters(), model.config.training.gradient_clip_val)
        optimizer.step()
        generator_value = float(loss.detach())
        if not np.isfinite(generator_value):
            raise FloatingPointError("Non-finite generator loss")
        generator_sum += generator_value
        generator_count += 1
        if scheduler:
            scheduler.step()
        if is_mgm:
            critic.requires_grad_(True)
        if iteration % args.save_every == 0 or iteration == args.iterations:
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize(args.device)
            record(iteration, generator_sum / generator_count,
                   critic_sum / critic_count if critic_count else None,
                   generator_count, critic_count, time.perf_counter() - interval_start)
            generator_sum = critic_sum = 0.0
            generator_count = critic_count = 0
            interval_start = time.perf_counter()
    if distributed:
        dist.destroy_process_group()
    return output / "last.pt"


@torch.no_grad()
def sample(method, model, sdf, scale, rng, steps=1):
    """Use the same pose prior and step integrator for all evaluated systems."""
    if method.startswith("mgm"):
        if steps != 1:
            raise ValueError("R-MGM uses exactly one denoiser evaluation")
        return draw_mgm(method, model, sdf, scale, rng)
    rotation, translation = prior(len(sdf), rng, sdf.device)
    rotation, translation = rotation.to(sdf.dtype), translation.to(sdf.dtype)
    for i in range(steps):
        start = torch.full((len(sdf), 1), i / steps, device=sdf.device, dtype=sdf.dtype)
        end = torch.full((len(sdf), 1), (i + 1) / steps, device=sdf.device, dtype=sdf.dtype)
        field = native_field(model, rotation, translation, sdf, scale, start, end if method == "rmf_mt_native" else start)
        rotation, translation = step(rotation, translation, field, 1 / steps)
    return rotation, translation

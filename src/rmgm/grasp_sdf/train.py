"""Matched SDF grasp training: native RMF-MT and manifold R-MGM/RFM."""

import copy
import json
from pathlib import Path

import numpy as np
import torch

from rmgm.grasp.geometry import inner, path, prior, step, vee
from rmgm.grasp.noise import perturb_critic_observation
from rmgm.grasp.ot import paired_targets
from rmgm.grasp.data import sha256, write_json
from .data import SDFData, author_imports
from .models import PoseDenoiser, critic_residual, denoising_loss, generator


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
             critic_noise, ot_epsilon):
    ids, r1, p1, sdf, scale = batch
    if critic_update:
        with torch.no_grad():
            r0, p0 = generator(model, sdf, scale, rng)
    else:
        r0, p0 = generator(model, sdf, scale, rng)
    r1, p1 = paired_targets(ids, r0, p0, r1, p1, pairing, rng,
                            translation_weight, ot_epsilon, 2000, 1e-3)
    folded = 0.5 * torch.rand(len(r1), 1, device=r1.device, dtype=r1.dtype, generator=rng)
    flip = torch.rand(len(r1), 1, device=r1.device, dtype=r1.dtype, generator=rng) < 0.5
    time = torch.where(flip, 1 - folded, folded)
    rt, pt, target = path(r0, p0, r1, p1, time)
    if critic_update:
        rt, pt, target = perturb_critic_observation(rt, pt, target, folded, rng, critic_noise)
    pred = critic_residual(critic, rt, pt, folded, sdf, scale)
    if critic_update:
        return inner(pred - target, pred - target, translation_weight).mean() / 6
    return (2 * inner(pred, target, translation_weight) - inner(pred, pred, translation_weight)).mean() / 6


def fit(args):
    """Train from an explicit prepared SDF manifest; save each stage."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    data = SDFData(args.manifest, args.device)
    rng = torch.Generator(device=args.device).manual_seed(args.seed + 10000)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    is_mgm = args.method.startswith("mgm")
    model = PoseDenoiser(args.width).to(args.device) if is_mgm else native_model(args.width, args.batch).to(args.device)
    if args.method == "rmf_mt_native":
        model.double()  # The released geomstats SO(3) path uses float64.
        torch.set_default_dtype(torch.float64)
    critic = None
    if is_mgm:
        # Train a single denoiser, then copy *all* weights to both independent models.
        if args.resume:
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
        critic = copy.deepcopy(model)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
        pairing = {"mgm": "independent", "mgm_ot_exact": "exact",
                   "mgm_ot_sinkhorn": "sinkhorn"}[args.method]
        if not args.resume:
            for _ in range(args.critic_warmup):
                batch = data.batch(args.batch, rng)
                loss = mgm_loss(model, critic, batch, rng, True, pairing,
                                args.translation_weight, args.critic_noise, args.ot_epsilon)
                critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                critic_opt.step()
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
    if args.resume:
        saved = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        if saved["method"] != args.method or saved["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("Resume method or dataset mismatch")
        for key in ("seed", "width", "batch", "lr", "translation_weight", "critic_steps",
                    "critic_noise", "ot_epsilon", "iterations"):
            if saved["config"][key] != getattr(args, key):
                raise ValueError(f"Resume configuration changed: {key}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler:
            scheduler.load_state_dict(saved["scheduler"])
        if critic:
            critic.load_state_dict(saved["critic"])
            critic_opt.load_state_dict(saved["critic_optimizer"])
        rng.set_state(saved["rng"])
        torch.set_rng_state(saved["torch_rng"])
        np.random.set_state(saved["numpy_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
        start = saved["step"]
    elif checkpoint_path.exists():
        raise FileExistsError(f"Run exists; use --resume: {checkpoint_path}")
    for iteration in range(start + 1, args.iterations + 1):
        if is_mgm:
            for _ in range(args.critic_steps):
                loss_c = mgm_loss(model, critic, data.batch(args.batch, rng), rng, True,
                                  pairing, args.translation_weight, args.critic_noise, args.ot_epsilon)
                critic_opt.zero_grad(set_to_none=True)
                loss_c.backward()
                critic_opt.step()
            critic.requires_grad_(False)
            loss = mgm_loss(model, critic, data.batch(args.batch, rng), rng, False,
                            pairing, args.translation_weight, args.critic_noise, args.ot_epsilon)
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
        if scheduler:
            scheduler.step()
        if is_mgm:
            critic.requires_grad_(True)
        if iteration % args.save_every == 0 or iteration == args.iterations:
            checkpoint = {"method": args.method, "step": iteration, "model": model.state_dict(),
                          "critic": critic.state_dict() if critic else None,
                          "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict() if scheduler else None,
                          "critic_optimizer": critic_opt.state_dict() if critic else None,
                          "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                          "numpy_rng": np.random.get_state(),
                          "cuda_rng": torch.cuda.get_rng_state(args.device) if str(args.device).startswith("cuda") else None,
                          "config": vars(args), "manifest_sha256": sha256(args.manifest)}
            temporary = output / "last.tmp.pt"
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            write_json(output / "status.json", {"step": iteration, "loss": float(loss.detach()),
                        "method": args.method, "native_author_pipeline": args.method == "rmf_mt_native"})
    return output / "last.pt"


@torch.no_grad()
def sample(method, model, sdf, scale, rng, steps=1):
    """Use the same pose prior and step integrator for all evaluated systems."""
    if method.startswith("mgm"):
        if steps != 1:
            raise ValueError("R-MGM uses exactly one denoiser evaluation")
        return generator(model, sdf, scale, rng)
    rotation, translation = prior(len(sdf), rng, sdf.device)
    rotation, translation = rotation.to(sdf.dtype), translation.to(sdf.dtype)
    for i in range(steps):
        start = torch.full((len(sdf), 1), i / steps, device=sdf.device, dtype=sdf.dtype)
        end = torch.full((len(sdf), 1), (i + 1) / steps, device=sdf.device, dtype=sdf.dtype)
        field = native_field(model, rotation, translation, sdf, scale, start, end if method == "rmf_mt_native" else start)
        rotation, translation = step(rotation, translation, field, 1 / steps)
    return rotation, translation

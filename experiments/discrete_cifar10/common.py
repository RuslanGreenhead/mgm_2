"""Shared configuration, CIFAR split, and atomic checkpoint helpers."""

import json
import os
from pathlib import Path

import torch

from rmgm.discrete_cifar10.data import CIFAR10Bytes


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    for key in ("base", "dropout", "sigma_data", "sigma_init", "batch_size",
                "lr_g", "lr_c", "grad_clip", "ema_decay", "critic_warmup", "critic_steps"):
        if key not in config:
            raise ValueError(f"Missing config key: {key}")
    return config


def data_split(archive: Path, valid_size: int, seed: int):
    images = CIFAR10Bytes(archive).images
    if not 0 < valid_size < len(images):
        raise ValueError("valid_size must lie between zero and train size")
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
    return images[order[valid_size:]], images[order[:valid_size]]


def batch(images: torch.Tensor, size: int, device: torch.device) -> torch.Tensor:
    index = torch.randint(len(images), (size,))
    return images[index].to(device)


def save(path: Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, staging)
    os.replace(staging, path)


def rng_state() -> dict:
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict):
    # Checkpoints may have been loaded onto CUDA; RNG setters require CPU bytes.
    torch.set_rng_state(state["cpu"].to(device="cpu", dtype=torch.uint8))
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.to(device="cpu", dtype=torch.uint8)
                                      for item in state["cuda"]])

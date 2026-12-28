"""Load either warmup or joint checkpoints and generate indexed latents."""

from pathlib import Path

import numpy as np
import torch

from rmgm.discrete_cifar10.networks import Generator


def load_generator(checkpoint: Path, device: torch.device) -> tuple[Generator, str, int]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "denoiser" in state:
        config, weights = state["config"], state["denoiser"]
        kind, step = "warmup", int(state["step"])
    elif "model" in state:
        config, weights = state["model"]["config"], state["model"]["ema"]
        kind, step = state["method"], int(state["model"]["step"])
    else:
        raise ValueError(f"Unrecognized discrete CIFAR checkpoint: {checkpoint}")
    model = Generator(config["base"], config["dropout"], config["sigma_data"],
                      config["sigma_init"]).to(device).eval()
    model.load_state_dict(weights)
    model.requires_grad_(False)
    return model, kind, step


def indexed_noise(seed: int, indices: range | list[int], device: torch.device) -> torch.Tensor:
    """Each image index has its own NumPy PCG64 stream, independent of batches."""
    if seed < 0 or any(index < 0 for index in indices):
        raise ValueError("Sampling seed and image indices must be nonnegative")
    latents = [np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
               .standard_normal((3, 32, 32), dtype=np.float32) for index in indices]
    return torch.from_numpy(np.stack(latents)).to(device)

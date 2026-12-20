"""Minibatch endpoint coupling for unconditional pixel-space MGM."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from scipy.optimize import linear_sum_assignment


def mean_squared_cost(generated: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Rows are generated images, columns are real images."""
    left = generated.detach().flatten(1).float()
    right = real.detach().flatten(1).float()
    return torch.cdist(left, right).square().div_(left.shape[1])


def sinkhorn_plan(cost: torch.Tensor, epsilon: float, iterations: int = 500,
                  tolerance: float = 1e-3) -> torch.Tensor:
    """Solve uniform-marginal entropic OT in the log domain."""
    if not math.isfinite(epsilon) or epsilon <= 0 or iterations < 1 or tolerance <= 0:
        raise ValueError("Expected positive finite epsilon, iterations, and tolerance")
    rows, columns = cost.shape
    kernel = -cost / epsilon
    v = cost.new_zeros(columns)
    for iteration in range(1, iterations + 1):
        u = -math.log(rows) - torch.logsumexp(kernel + v[None, :], dim=1)
        v = -math.log(columns) - torch.logsumexp(kernel + u[:, None], dim=0)
        if iteration % 10 == 0 or iteration == iterations:
            log_plan = kernel + u[:, None] + v[None, :]
            row_mass = torch.logsumexp(log_plan, dim=1).exp()
            relative_error = (row_mass * rows - 1).abs().max()
            if relative_error.item() <= tolerance:
                return log_plan.exp()
    raise RuntimeError(f"Sinkhorn did not converge in {iterations} iterations "
                       f"(relative row error {relative_error.item():.3g})")


def partner_indices(cost: torch.Tensor, method: str, *, epsilon: float,
                    iterations: int, seed: int) -> torch.Tensor:
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or not cost.numel():
        raise ValueError("Pairing requires a nonempty square minibatch cost")
    if not torch.isfinite(cost).all():
        raise ValueError("Non-finite minibatch cost")
    if method == "exact":
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
        indices = torch.empty(cost.shape[0], dtype=torch.long, device=cost.device)
        indices[torch.as_tensor(rows, device=cost.device)] = torch.as_tensor(
            columns, device=cost.device)
        return indices
    if method == "sinkhorn":
        probabilities = sinkhorn_plan(cost, epsilon, iterations)
        rng = torch.Generator(device=cost.device).manual_seed(seed)
        # One conditional draw per source row. Marginals hold in expectation.
        return torch.multinomial(probabilities, 1, generator=rng).squeeze(1)
    raise ValueError(f"Unknown OT pairing: {method}")


def gather_batch(batch: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return batch
    gathered = [torch.empty_like(batch) for _ in range(world_size)]
    dist.all_gather(gathered, batch.contiguous())
    return torch.cat(gathered)


@torch.no_grad()
def pair_real_images(real: torch.Tensor, generated: torch.Tensor, method: str,
                     *, epsilon: float, iterations: int, seed: int) -> torch.Tensor:
    """Return each local generator row's selected real endpoint in rank order."""
    if method == "independent":
        return real
    if real.shape != generated.shape:
        raise ValueError("Expected equally sized real and generated batches")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    global_real = gather_batch(real.detach(), world_size)
    global_generated = gather_batch(generated.detach(), world_size)
    indices = torch.empty(len(global_real), dtype=torch.long, device=real.device)
    error = None
    if rank == 0:
        try:
            cost = mean_squared_cost(global_generated, global_real)
            indices.copy_(partner_indices(cost, method, epsilon=epsilon,
                                          iterations=iterations, seed=seed))
        except (ValueError, RuntimeError) as exc:
            error = exc
            indices.fill_(-1)
    if world_size > 1:
        dist.broadcast(indices, src=0)
    if error is not None:
        raise error
    if indices[0].item() < 0:
        raise RuntimeError("Rank 0 failed to solve the endpoint coupling")
    start = rank * len(real)
    return global_real.index_select(0, indices[start:start + len(real)])

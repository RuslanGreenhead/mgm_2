"""Object-conditional endpoint pairing on SO(3) x normalized R3."""

import torch
from scipy.optimize import linear_sum_assignment


def pairwise_cost(r0, p0, r1, p1, translation_weight=1.0):
    """Squared product geodesic cost, in radians and normalized mesh units."""
    relative = r0[:, None].transpose(-1, -2) @ r1[None]
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    sine = torch.linalg.vector_norm(torch.stack((
        relative[..., 2, 1] - relative[..., 1, 2],
        relative[..., 0, 2] - relative[..., 2, 0],
        relative[..., 1, 0] - relative[..., 0, 1]), -1), dim=-1) / 2
    angle = torch.atan2(sine, cosine)
    return angle.square() + translation_weight * (p0[:, None] - p1[None]).square().sum(-1)


def sinkhorn_plan(cost, epsilon=0.5, iterations=2000, tolerance=1e-3):
    """Log-domain entropic OT with uniform marginals; reject unconverged plans."""
    if epsilon <= 0 or iterations < 1 or tolerance <= 0:
        raise ValueError("Sinkhorn epsilon, iterations, and tolerance must be positive")
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or not torch.isfinite(cost).all():
        raise ValueError("Expected a finite square cost matrix")
    n = len(cost)
    log_kernel = -cost.detach().double() / epsilon
    log_mass = -torch.log(torch.tensor(float(n), device=cost.device, dtype=torch.float64))
    log_u = torch.zeros(n, device=cost.device, dtype=torch.float64)
    log_v = torch.zeros_like(log_u)
    for iteration in range(iterations):
        log_u = log_mass - torch.logsumexp(log_kernel + log_v[None], dim=1)
        log_v = log_mass - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
        if (iteration + 1) % 10 and iteration + 1 != iterations:
            continue
        log_plan = log_kernel + log_u[:, None] + log_v[None]
        plan = log_plan.exp()
        error = torch.maximum((plan.sum(0) - 1 / n).abs().max(),
                              (plan.sum(1) - 1 / n).abs().max())
        if float(error) <= tolerance / n:
            return plan
    raise RuntimeError(f"Sinkhorn marginals did not converge: max error={float(error):.3g}")


def paired_targets(ids, r0, p0, r1, p1, mode, rng, translation_weight=1.0,
                   epsilon=0.5, iterations=2000, tolerance=1e-3):
    """Pair only poses of the same object; decisions have no pathwise gradient."""
    if mode == "independent":
        return r1, p1
    if mode not in ("exact", "sinkhorn"):
        raise ValueError(f"Unknown pairing: {mode}")
    order = torch.empty(len(ids), dtype=torch.long, device=ids.device)
    with torch.no_grad():
        for object_id in ids.unique(sorted=True):
            rows = (ids == object_id).nonzero(as_tuple=True)[0]
            if len(rows) == 1:
                order[rows] = rows
                continue
            cost = pairwise_cost(r0[rows].detach(), p0[rows].detach(),
                                 r1[rows], p1[rows], translation_weight)
            if not torch.isfinite(cost).all():
                raise ValueError("Non-finite OT cost")
            if mode == "exact":
                left, right = linear_sum_assignment(cost.cpu().double().numpy())
                if not (left == list(range(len(rows)))).all():
                    raise RuntimeError("Unexpected assignment row order")
                chosen = torch.as_tensor(right, dtype=torch.long, device=ids.device)
            else:
                plan = sinkhorn_plan(cost, epsilon, iterations, tolerance)
                chosen = torch.multinomial(plan / plan.sum(1, keepdim=True), 1,
                                           replacement=True, generator=rng).flatten()
            order[rows] = rows[chosen]
    return r1[order], p1[order]

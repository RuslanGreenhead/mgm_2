"""Small checks for the categorical geometry and common generator output."""

import torch

from rmgm.discrete_cifar10.geometry import decode, inner, path, target
from rmgm.discrete_cifar10.networks import Generator
from experiments.discrete_cifar10.sampling import indexed_noise


def test_product_geodesic_and_tangent():
    labels = torch.randint(256, (2, 3, 32, 32), generator=torch.Generator().manual_seed(3))
    end = target(labels)
    start = Generator(base=8, dropout=0)(torch.randn(2, 3, 32, 32))
    point, velocity = path(start, end, torch.full((2, 1, 1, 1, 1), 0.4))
    assert torch.allclose(point.square().sum(2), torch.ones_like(labels).float(), atol=1e-5)
    assert point.min() >= 0
    assert torch.allclose((point * velocity).sum(2), torch.zeros_like(labels).float(), atol=1e-5)
    assert torch.isfinite(inner(velocity, velocity))
    assert torch.equal(decode(end), labels.to(torch.uint8))


def test_indexed_latents_ignore_batch_boundaries():
    device = torch.device("cpu")
    together = indexed_noise(2024, [2, 7, 13], device)
    separate = torch.cat([indexed_noise(2024, [index], device)
                          for index in (2, 7, 13)])
    assert torch.equal(together, separate)
    assert not torch.equal(together[0], indexed_noise(2025, [2], device)[0])

"""CPU checks for the endpoint coupling used by the original MGM experiment."""

import unittest

import torch

from experiments.cifar10_mgm_ot.coupling import (
    mean_squared_cost,
    pair_real_images,
    partner_indices,
    sinkhorn_plan,
)


def images(*values):
    return torch.tensor(values, dtype=torch.float32).view(-1, 1, 1, 1)


class PairingTests(unittest.TestCase):
    def test_independent_path_leaves_pairs_and_rng_unchanged(self):
        real = images(0, 1)
        generated = images(1, 0)
        state = torch.random.get_rng_state()
        paired = pair_real_images(real, generated, "independent",
                                  epsilon=0.05, iterations=500, seed=4)
        self.assertIs(paired, real)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_exact_assignment_and_live_generator_gradient(self):
        real = images(0, 1, 2)
        generated = images(1.9, 0.1, 1.1).requires_grad_()
        paired = pair_real_images(real, generated, "exact",
                                  epsilon=0.05, iterations=500, seed=4)
        torch.testing.assert_close(paired, images(2, 0, 1))
        self.assertFalse(paired.requires_grad)
        (paired - generated).square().mean().backward()
        torch.testing.assert_close(generated.grad, 2 * (generated.detach() - paired) / 3)

    def test_sinkhorn_balances_marginals_and_samples_reproducibly(self):
        real = images(0, 0.3, 1.0)
        generated = images(0.9, 0.0, 0.35)
        cost = mean_squared_cost(generated, real)
        plan = sinkhorn_plan(cost, epsilon=0.1)
        uniform = torch.full((3,), 1 / 3)
        torch.testing.assert_close(plan.sum(dim=1), uniform, atol=4e-4, rtol=0)
        torch.testing.assert_close(plan.sum(dim=0), uniform, atol=4e-4, rtol=0)
        kwargs = dict(epsilon=0.1, iterations=500, seed=7)
        before = torch.random.get_rng_state()
        indices = partner_indices(cost, "sinkhorn", **kwargs)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(indices, partner_indices(cost, "sinkhorn", **kwargs)))
        self.assertTrue(((0 <= indices) & (indices < len(real))).all())
        self.assertLess((cost * plan).sum().item(), cost.mean().item())


if __name__ == "__main__":
    unittest.main()

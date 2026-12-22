"""Numerical contracts for the four public-example grasp methods."""

import unittest

import numpy as np
import torch

from rmgm.grasp.evaluation import distribution_metrics
from rmgm.grasp.geometry import exp, log, rotation_residual
from rmgm.grasp.noise import perturb_critic_observation
from rmgm.grasp.ot import paired_targets, pairwise_cost, sinkhorn_plan


class PairingTests(unittest.TestCase):
    def test_product_cost_is_geodesic_not_chordal(self):
        eye = torch.eye(3)[None]
        turn = exp(torch.tensor([[0., 0., torch.pi / 2]]))
        cost = pairwise_cost(eye, torch.zeros(1, 3), turn, torch.tensor([[2., 0., 0.]]), 0.5)
        self.assertAlmostEqual(float(cost[0, 0]), float((torch.pi / 2) ** 2 + 2), places=5)

    def test_exact_pairs_stay_within_object_and_are_permutations(self):
        ids = torch.tensor([0, 1, 0, 1])
        r = torch.eye(3).repeat(4, 1, 1)
        p0 = torch.tensor([[10., 0, 0], [20., 0, 0], [0., 0, 0], [0., 0, 0]])
        p1 = torch.tensor([[0., 0, 0], [0., 0, 0], [10., 0, 0], [20., 0, 0]])
        _, paired = paired_targets(ids, r, p0, r, p1, "exact", torch.Generator().manual_seed(1))
        torch.testing.assert_close(paired, p0)

    def test_sinkhorn_has_uniform_marginals_and_samples_within_object(self):
        cost = torch.tensor([[0., 3., 6.], [2., 0., 3.], [6., 2., 0.]])
        plan = sinkhorn_plan(cost, epsilon=0.5)
        torch.testing.assert_close(plan.sum(0), torch.full((3,), 1 / 3, dtype=torch.float64), atol=1e-3, rtol=0)
        torch.testing.assert_close(plan.sum(1), torch.full((3,), 1 / 3, dtype=torch.float64), atol=1e-3, rtol=0)
        ids = torch.tensor([0, 1, 0, 1])
        r = torch.eye(3).repeat(4, 1, 1)
        p = torch.tensor([[0., 0, 0], [100., 0, 0], [1., 0, 0], [101., 0, 0]])
        _, target = paired_targets(ids, r, p, r, p, "sinkhorn", torch.Generator().manual_seed(3))
        self.assertTrue(bool((target[ids == 0, 0] < 10).all()))
        self.assertTrue(bool((target[ids == 1, 0] > 90).all()))


class CriticNoiseTests(unittest.TestCase):
    def test_transport_preserves_product_norm_and_zero_scale_is_identity(self):
        r = exp(torch.randn(16, 3) * 0.5)
        p = torch.randn(16, 3)
        v = torch.randn(16, 6)
        t = torch.full((16, 1), 0.25)
        rn, pn, vn = perturb_critic_observation(r, p, v, t, torch.Generator().manual_seed(2), 0.02)
        self.assertLess(max(rotation_residual(rn).values()), 1e-5)
        torch.testing.assert_close(vn.norm(dim=-1), v.norm(dim=-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vn[:, 3:], v[:, 3:])
        self.assertFalse(torch.equal(pn, p))
        self.assertIs(perturb_critic_observation(r, p, v, t, torch.Generator(), 0)[0], r)


class MetricTests(unittest.TestCase):
    def test_unbiased_mmd_and_nearest_reference(self):
        r = np.repeat(np.eye(3)[None], 2, axis=0)
        p = np.array([[0., 0, 0], [1., 0, 0]])
        result = distribution_metrics(r, p, r, p, 0.1)
        kernels = [np.exp(-1 / (2 * h * h)) for h in (0.5, 1, 2, 4)]
        self.assertAlmostEqual(result["mmd2_unbiased_fixed_chordal_product_kernel"],
                               float(np.mean([k - 1 for k in kernels])), places=12)
        self.assertAlmostEqual(result["nearest_joint_reference_translation_error_m"], 0)
        self.assertAlmostEqual(result["nearest_joint_reference_rotation_error_deg"], 0)


if __name__ == "__main__":
    unittest.main()

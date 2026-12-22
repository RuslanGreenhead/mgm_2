"""Geometry, data-alignment, metric, and update checks for promoter R-MGM."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rmgm.dna.data import PromoterArrays
from rmgm.dna.evaluation import kmer_counts, kmer_pearson
from rmgm.dna.geometry import (critic_orthant_jitter, fisher_rao_distance, from_logits,
                               path, sphere_exp, sphere_log, target_sphere)
from rmgm.dna.method import PromoterRMGM
from rmgm.dna.networks import EDMGenerator
from experiments.dna.warmup_edm import sample_sigmas


class GeometryTests(unittest.TestCase):
    def test_geodesic_endpoints_velocity_and_fisher_scale(self):
        torch.manual_seed(3)
        x = from_logits(torch.randn(2, 7, 4, requires_grad=True))
        y = target_sphere(torch.randint(0, 4, (2, 7)))
        delta = sphere_log(x, y)
        torch.testing.assert_close(sphere_exp(x, delta), y, atol=2e-5, rtol=2e-5)
        start, _ = path(x, y, torch.zeros(2, 1, 1))
        end, _ = path(x, y, torch.ones(2, 1, 1))
        torch.testing.assert_close(start, x, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(end, y, atol=2e-5, rtol=2e-5)
        t = torch.full((2, 1, 1), 0.37)
        point, velocity = path(x, y, t)
        plus, _ = path(x, y, t + 1e-4)
        minus, _ = path(x, y, t - 1e-4)
        torch.testing.assert_close((plus - minus) / 2e-4, velocity, atol=1e-3, rtol=1e-3)
        self.assertLess(float((point * velocity).sum(-1).abs().max()), 1e-5)
        self.assertTrue(torch.all(point >= -1e-6))
        expected = 2 * torch.linalg.vector_norm(torch.linalg.vector_norm(delta, dim=-1), dim=-1)
        torch.testing.assert_close(fisher_rao_distance(x, y), expected, atol=2e-5, rtol=2e-5)

    def test_boundary_and_generator_gradient(self):
        labels = torch.tensor([[0, 1, 2, 3, 4]])
        y = target_sphere(labels)
        self.assertTrue(torch.equal(y[0, 4], torch.full((4,), 0.5)))
        logits = torch.randn(1, 5, 4, requires_grad=True)
        x = from_logits(logits)
        midpoint, velocity = path(x, y, torch.full((1, 1, 1), 0.5))
        (midpoint.square().sum() + velocity.square().sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_critic_jitter_stays_on_positive_sphere_and_transports_target(self):
        x = target_sphere(torch.tensor([[0, 1, 2, 3, 4]]))
        velocity = torch.randn(x.shape)
        velocity -= (velocity * x).sum(-1, keepdim=True) * x
        time = torch.full((1, 1, 1), 0.5)
        noisy, transported = critic_orthant_jitter(
            x, velocity, time, 0.02, torch.Generator().manual_seed(7))
        self.assertTrue(torch.all(noisy >= 0))
        torch.testing.assert_close(noisy.square().sum(-1), torch.ones(1, 5), atol=1e-6, rtol=1e-6)
        self.assertLess(float((noisy * transported).sum(-1).abs().max()), 1e-6)
        torch.testing.assert_close(transported.norm(dim=-1), velocity.norm(dim=-1), atol=1e-5, rtol=1e-5)
        angle = torch.acos((x * noisy).sum(-1).clamp(-1, 1))
        self.assertTrue(torch.all(angle <= 0.02001))
        self.assertGreater(float(angle.mean()), 0)
        zero, original = critic_orthant_jitter(
            x, velocity, time, 0.0, torch.Generator().manual_seed(7))
        self.assertIs(zero, x)
        self.assertIs(original, velocity)


class MetricTests(unittest.TestCase):
    def test_pooled_kmers_and_unknowns(self):
        labels = np.array([[0, 1, 2, 3, 0, 1, 4], [0, 1, 2, 3, 0, 1, 2]], dtype=np.uint8)
        counts = kmer_counts(labels)
        self.assertEqual(int(counts.sum()), 3)
        self.assertAlmostEqual(kmer_pearson(counts, counts), 1.0)


class MethodTests(unittest.TestCase):
    def test_edm_conditioning_and_critic_handoff(self):
        config = {"width": 8, "critic_width": 8, "blocks": 1,
                  "generator_type": "edm", "edm_sigma_data": 0.5,
                  "edm_sigma_init": 2.5}
        denoiser = EDMGenerator(8, 1)
        model = PromoterRMGM(config, torch.device("cpu"))
        model.initialize_from_edm(denoiser.state_dict())
        torch.testing.assert_close(model.critic.denoiser.state_dict(), denoiser.state_dict())
        point = target_sphere(torch.randint(0, 4, (2, 32)))
        signal = torch.rand(2, 32, 1)
        low = denoiser.denoise(point, 0.1, signal)
        high = denoiser.denoise(point, 2.5, signal)
        self.assertGreater(float((low - high).abs().max()), 1e-3)
        output = model.critic(torch.full((2, 1, 1), 0.2), point, signal)
        self.assertLess(float((output * point).sum(-1).abs().max()), 1e-5)
        generated = model.generator(torch.randn(2, 32, 4), signal)
        torch.testing.assert_close(generated.square().sum(-1), torch.ones(2, 32),
                                   atol=1e-5, rtol=1e-5)
        sigmas = sample_sigmas(1000, 2.5, torch.device("cpu"),
                               torch.Generator().manual_seed(5))
        self.assertLessEqual(float(sigmas.max()), 2.5)

    def test_denoiser_initialization_and_joint_update(self):
        config = {"width": 8, "critic_width": 8, "blocks": 1,
                  "critic_warmup": 0, "critic_steps": 1}
        device = torch.device("cpu")
        denoiser = PromoterRMGM(config, device).generator
        model = PromoterRMGM(config, device)
        original_head = {key: value.clone() for key, value in model.critic.net.head.state_dict().items()}

        model.initialize_from_denoiser(denoiser.state_dict())
        torch.testing.assert_close(model.generator.state_dict(), denoiser.state_dict())
        torch.testing.assert_close(model.ema.state_dict(), denoiser.state_dict())
        torch.testing.assert_close(model.critic.net.blocks.state_dict(), denoiser.net.blocks.state_dict())
        torch.testing.assert_close(model.critic.net.head.state_dict(), original_head)
        point = target_sphere(torch.randint(0, 4, (2, 32)))
        signal = torch.rand(2, 32, 1)
        early = model.critic(torch.full((2, 1, 1), 0.1), point, signal)
        late = model.critic(torch.full((2, 1, 1), 0.4), point, signal)
        torch.testing.assert_close(early, late)
        torch.testing.assert_close((point * early).sum(-1), torch.zeros(2, 32), atol=1e-6, rtol=0)

        result = model.update(point.argmax(-1), signal, torch.Generator().manual_seed(7))
        self.assertTrue(result["generator_updated"])
        self.assertTrue(np.isfinite(result["critic_loss"]))
        self.assertTrue(np.isfinite(result["generator_loss"]))
        self.assertFalse(torch.equal(model.critic.net.head[-1].weight, original_head["2.weight"]))
        self.assertFalse(torch.equal(model.generator.net.head[-1].weight, denoiser.net.head[-1].weight))

    def test_noisy_critic_update_and_clean_generator_path(self):
        config = {"width": 8, "critic_width": 8, "blocks": 1, "critic_warmup": 0,
                  "critic_steps": 1, "critic_noise_angle": 0.02}
        method = PromoterRMGM(config, torch.device("cpu"))
        labels = torch.randint(0, 4, (2, 32))
        signal = torch.rand(2, 32, 1)
        clean = method.observation(labels, signal, torch.Generator().manual_seed(4))
        noisy = method.observation(labels, signal, torch.Generator().manual_seed(4), critic_noise=True)
        torch.testing.assert_close(clean[0], noisy[0])
        self.assertGreater(float((clean[1] - noisy[1]).abs().max()), 0)
        self.assertTrue(torch.all(noisy[1] >= 0))
        result = method.update(labels, signal, torch.Generator().manual_seed(5))
        self.assertTrue(result["generator_updated"])
        self.assertTrue(np.isfinite(result["critic_loss"]))
        self.assertTrue(np.isfinite(result["generator_loss"]))

    def test_conditional_update_and_checkpoint(self):
        config = {"width": 8, "critic_width": 8, "blocks": 1, "critic_warmup": 1,
                  "critic_steps": 1, "ema_decay": 0.9}
        method = PromoterRMGM(config, torch.device("cpu"))
        rng = torch.Generator().manual_seed(4)
        labels = torch.randint(0, 4, (2, 32))
        signal = torch.rand(2, 32, 1)
        self.assertFalse(method.update(labels, signal, rng)["generator_updated"])
        self.assertTrue(method.update(labels, signal, rng)["generator_updated"])
        self.assertEqual((method.critic_updates, method.generator_updates), (2, 1))
        sample = method.sample(signal, rng)
        self.assertEqual(sample.shape, (2, 32, 4))
        torch.testing.assert_close(sample.square().sum(-1), torch.ones(2, 32), atol=1e-5, rtol=1e-5)
        restored = PromoterRMGM(config, torch.device("cpu"))
        restored.load_state_dict(method.state_dict())
        self.assertEqual(restored.iteration, 2)


class PreparedDataTests(unittest.TestCase):
    def test_joint_shift(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            length = 1044
            np.save(path / "train_labels.npy", np.tile(np.arange(length, dtype=np.uint8) % 4, (2, 1)))
            np.save(path / "train_signal.npy", np.tile(np.arange(length, dtype=np.float32), (2, 1)))
            (path / "manifest.json").write_text(json.dumps({"flank": 10}))
            dataset = PromoterArrays(path, "train", shift=10, seed=7)
            labels, signal = dataset[0]
            self.assertEqual(labels.shape, (1024,))
            self.assertTrue(torch.equal(labels, signal[:, 0].long() % 4))


if __name__ == "__main__":
    unittest.main()

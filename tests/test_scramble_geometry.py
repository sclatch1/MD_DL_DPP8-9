"""Regression checks for rigid molecular augmentation, without dataset files."""

import math
import unittest

import torch

from src.training.batch_preprocessing import prepare_image_batch, prepare_sequence_batch

from src.training.batch_preprocessing import _rodrigues_rotation_matrix, scramble_coordinates


class ScrambleGeometryTests(unittest.TestCase):
    def test_scaling_preserves_translation_and_padding(self):
        coords = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [0., 4., 0.],
                                [0., 0., 6.], [999., 999., 999.]]])
        batch = dict(data=coords, num_atoms=[4], labels=[0])
        for prepare in (prepare_image_batch, prepare_sequence_batch):
            for scramble in (True, False):
                options = dict(scramble=scramble, seed=42)
                raw, _ = prepare(batch, "cpu", **options)
                stats = dict(mean=[1., 2., 3.], std=[2., 3., 4.])
                rgb, _ = prepare(batch, "cpu", channel_stats=stats, **options)
                if rgb.ndim == 4:
                    rgb = rgb.flatten(2).transpose(1, 2)
                    raw = raw.flatten(2).transpose(1, 2)
                recovered = rgb[:, :4] * (torch.tensor(stats["std"]) + 1e-6) + torch.tensor(stats["mean"])
                torch.testing.assert_close(recovered, raw[:, :4], atol=1e-5, rtol=1e-5)
                self.assertEqual(bool(raw[:, :4].mean(1).norm() > 0.01), scramble)
                self.assertFalse(rgb[:, 4:].count_nonzero())
                self.assertFalse(raw[:, 4:].count_nonzero())

    def test_rotation_preserves_geometry_and_aligns_directions(self):
        source = torch.tensor([1., 0., 0.], dtype=torch.float64)
        for angle in (0., 1e-6, 0.3, 1.2, math.pi - 1e-6):
            with self.subTest(angle=angle):
                target = torch.tensor([math.cos(angle), math.sin(angle), 0.], dtype=torch.float64)
                rotation = _rodrigues_rotation_matrix(source, target, source.device)
                torch.testing.assert_close(rotation @ source, target)
                torch.testing.assert_close(rotation.T @ rotation, torch.eye(3, dtype=source.dtype))
                torch.testing.assert_close(torch.linalg.det(rotation), torch.tensor(1., dtype=source.dtype))

    def test_batched_scramble_preserves_distances_padding_and_seed(self):
        generator = torch.Generator().manual_seed(7)
        original = torch.randn(32, 12, 3, generator=generator, dtype=torch.float64)
        counts = torch.tensor([1, 2, 5, 12] * 8)
        for sample, count in zip(original, counts):
            sample[count:] = 0
        # A coincident first atom pair must also remain a rigid transformation.
        original[2, 1] = original[2, 0]
        result = scramble_coordinates(original, counts, seed=42)
        repeated = scramble_coordinates(original, counts, seed=42)
        torch.testing.assert_close(result, repeated)
        self.assertTrue(torch.isfinite(result).all())
        for before, after, count in zip(original, result, counts):
            torch.testing.assert_close(torch.pdist(before[:count]), torch.pdist(after[:count]))
            torch.testing.assert_close(after[count:], before[count:], rtol=0, atol=0)
        self.assertFalse(torch.equal(original, result))


if __name__ == '__main__':
    unittest.main()

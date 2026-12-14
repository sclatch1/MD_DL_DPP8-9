"""Checks for the reference-style batched geometry transform."""

import unittest

import torch

from src.training.batch_preprocessing import (
    _center_coordinates,
    _make_seeded_generator,
    scramble_coordinates,
    rotate_coordinates,
    translate_coordinates,
)


class ReferenceTransformationTests(unittest.TestCase):
    def test_composition_is_center_rotate_then_translate(self):
        coords = torch.tensor([
            [[1., 2., 3.], [2., 4., 7.], [5., 8., 9.], [999., 999., 999.]],
            [[-4., 3., 2.], [0., 4., 2.], [888., 888., 888.], [888., 888., 888.]],
        ])
        counts = torch.tensor([3, 2])
        generator = _make_seeded_generator(42, "cpu")
        centered = _center_coordinates(coords, counts)
        rotated = rotate_coordinates(centered, counts, generator=generator)
        expected = translate_coordinates(rotated, counts, generator=generator)
        actual = scramble_coordinates(coords, counts, seed=42)

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, scramble_coordinates(coords, counts, seed=42))
        self.assertEqual(actual[0, 3].count_nonzero().item(), 0)
        self.assertEqual(actual[1, 2:].count_nonzero().item(), 0)
        for before, after, count in zip(coords, actual, counts):
            torch.testing.assert_close(torch.pdist(before[:count]), torch.pdist(after[:count]))
            self.assertLessEqual(after[:count].mean(0).norm().item(), 45.00001)

    def test_sphere_sample_is_bounded_and_independent_of_initial_position(self):
        coords = torch.randn(256, 4, 3, generator=torch.Generator().manual_seed(7),
                             dtype=torch.float64)
        counts = torch.full((256,), 4)
        original = scramble_coordinates(coords, counts, seed=17)
        shifted = scramble_coordinates(coords + torch.tensor([100., -50., 20.]), counts, seed=17)
        torch.testing.assert_close(original, shifted)
        centers = original.mean(dim=1)
        self.assertTrue(bool((centers.norm(dim=1) <= 45.00001).all()))
        self.assertTrue(bool((centers.norm(dim=1) > 20).any()))


if __name__ == "__main__":
    unittest.main()

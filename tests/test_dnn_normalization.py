import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from src.cli.preprocess_images import main
from src.config.training_config import TrainingConfig
from src.data.data_loading.SafetensorsDataset import ShardedSafetensorsDataset
from src.training.batch_preprocessing import prepare_image_batch, prepare_sequence_batch, compute_training_channel_stats
from src.training.metric_functions import _prepare_evaluation_batch


class DNNNormalizationTests(unittest.TestCase):
    def test_training_fit_and_export_match_across_batch_sizes(self):
        for rotate in (False, True):
            for translate in (False, True):
                with self.subTest(rotate=rotate, translate=translate):
                    self.check_export(rotate=rotate, translate=translate)

    def check_export(self, **options):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(dict(total_samples=3, n_shards=1), root / "train_metadata.pt")
            coords = torch.arange(36).float().reshape(3, 4, 3)
            coords[0, 2:] = 9999
            counts = torch.tensor([2, 4, 3])
            save_file(dict(data=coords, num_atoms=counts, labels=torch.arange(3)),
                      root / "train_shard_0000_of_0001.safetensors")
            dataset = ShardedSafetensorsDataset(root, "train")
            stats = compute_training_channel_stats(DataLoader(dataset, batch_size=2), "cpu", **options)
            batch = next(iter(DataLoader(dataset, batch_size=3)))
            raw, _ = prepare_sequence_batch(batch, "cpu", scramble=True, **options)
            valid = torch.arange(4)[None, :] < counts[:, None]
            atoms = raw[valid]
            mean, std = atoms.mean(0), atoms.std(0, correction=0)
            torch.testing.assert_close(torch.tensor(stats["mean"]), mean)
            torch.testing.assert_close(torch.tensor(stats["std"]), std)

            config = TrainingConfig(channel_stats=stats, **options)
            config.save(root)
            prepare = config.configure_batch_preparation(prepare_image_batch)
            images, _ = _prepare_evaluation_batch(prepare, batch, "cpu", True, 17)
            pixels = images.flatten(2).transpose(1, 2)
            torch.testing.assert_close(pixels[:, :4][valid], (atoms - mean) / (std + 1e-6))
            self.assertEqual(pixels.count_nonzero(), pixels[:, :4][valid].count_nonzero())

            with patch.object(sys, "argv", ["preprocess_images", "--input-dir", str(root),
                    "--output-dir", str(root / "images"), "--batch-size", "1",
                    "--config", str(root / "training_config.json")]):
                main()
            files = sorted((root / "images").rglob("*.safetensors"))
            torch.testing.assert_close(torch.cat([load_file(p)["images"] for p in files]), images)

    def test_independent_transforms(self):
        batch = dict(data=torch.tensor([[[1., 0., 0.], [3., 0., 0.]]]), labels=[0],
                     transforms=torch.tensor([[0., 1., 0., 0., 0., 0.5]]))
        for rotate in (False, True):
            for translate in (False, True):
                config = TrainingConfig(normalize=False, rotate=rotate, translate=translate)
                prepare = config.configure_batch_preparation(prepare_sequence_batch)
                coords, _ = prepare(batch, "cpu", scramble=True)
                direction = [0., 2., 0.] if rotate else [2., 0., 0.]
                torch.testing.assert_close(coords[0, 1] - coords[0, 0], torch.tensor(direction))
                centroid = torch.tensor([0., 0., 22.5 if translate else 0.])
                torch.testing.assert_close(coords[0].mean(0), centroid)
                baseline, _ = prepare(batch, "cpu", scramble=False)
                torch.testing.assert_close(baseline, batch["data"] - batch["data"].mean(1))

    def test_missing_stats_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing training"):
            TrainingConfig().configure_batch_preparation(prepare_image_batch)

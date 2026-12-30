import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from src.cli.aggregate_attributions import aggregate, main
from src.interpretability.shard_results import ShardWriter


class AttributionMeansTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.maps = self.root / 'saliency_maps'
        self.maps.mkdir()
        (self.root / 'layer_randomization').mkdir()

    def write(self, index, rows, method='saliency', split='test'):
        name = f'shard_{index:04d}.safetensors'
        sample = dict(normalize=True, split=split, source_shard=name, tensor_file='unused')
        with ExitStack() as stack:
            writer = ShardWriter(self.root, name, method, ['conv1'], 42, sample, stack)
            for i, (label, pred, target, atoms, value) in enumerate(rows):
                sample.update(label=label, num_atoms=atoms, source_index=i, index_in_file=i)
                image = torch.tensor([[value, -2.], [3., 99.]])
                data = image[None] if method == 'rise' else torch.stack([image, -image, image])
                maps = {method: data[None], 'ig_convergence_delta': torch.tensor(0.)}
                trained = SimpleNamespace(target=target, maps=maps,
                                          logits=torch.eye(2)[pred:pred + 1])
                writer.append(sample, trained, '00' * 32, [{'score': 0.}])
            writer.finish()

    def test_selection_and_weighting(self):
        self.write(1, [(0, 0, 0, 2, -3), (0, 0, 0, 2, 8), (1, 1, 1, 2, 7)])
        self.write(0, [(0, 1, 0, 2, 100), (0, 0, 1, 2, 100),
                       (0, 0, 0, 2, 1), (0, 0, 0, 3, 5)])
        limited = load_file(aggregate(self.maps, limit=2))
        self.assertEqual(limited['counts'].tolist(), [2, 1, 1])
        self.assertEqual(limited['labels'].tolist(), [0, 0, 1])
        self.assertEqual(limited['num_atoms'].tolist(), [2, 3, 2])
        self.assertEqual(limited['mean'].tolist(), [[[6, 6], [0, 0]], [[15, 6], [9, 0]],
                                                   [[21, 6], [0, 0]]])
        main(['--input-dir', str(self.maps), '--all-frames'])
        full = load_file(self.maps / 'class_means.safetensors')
        self.assertEqual(full['counts'].tolist(), [3, 1, 1])
        self.assertEqual(full['mean'][0, 0, 0].item(), 12)

    def test_default_cap(self):
        self.write(0, [(0, 0, 0, 1, 2)] * 1000 + [(0, 0, 0, 1, 100)])
        result = load_file(aggregate(self.maps))
        self.assertEqual(result['counts'].item(), 1000)
        self.assertEqual(result['mean'].sum().item(), 6)

    def test_rise_and_mixed_split(self):
        self.write(0, [(1, 1, 1, 1, 4)], 'rise')
        self.assertEqual(load_file(aggregate(self.maps))['mean'].sum().item(), 4)
        self.write(1, [(1, 1, 1, 1, 4)], 'rise', 'val')
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            aggregate(self.maps)

    def test_no_matching_frames(self):
        self.write(0, [(1, 0, 0, 3, 5)], 'integrated_gradients')
        with self.assertRaisesRegex(ValueError, 'No correctly'):
            aggregate(self.maps)

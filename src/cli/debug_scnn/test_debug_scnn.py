import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.cli.debug_scnn import check_metadata, main
from src.interpretability.results import _image_digest
from src.models.SCNN import SCNN


class TestSCNN(unittest.TestCase):
    def setUp(self):
        stats = dict(mean=[0, 0, 0], std=39.07)
        self.config = dict(model_class='SCNN', model_args={}, normalize=True, channel_stats=stats,
                           scramble=True, scramble_eval=True)
        self.meta = dict(source_xyz='scrambled', scramble='false', normalize='true',
                         channel_stats=json.dumps(dict(stats, center_frames=False)))

    def test_scramble_policy(self):
        self.assertFalse(check_metadata(self.meta, self.config, 'test'))
        self.config['scramble_eval'] = False
        self.assertTrue(check_metadata(self.meta, self.config, 'test'))
        self.assertFalse(check_metadata(self.meta, self.config, 'train'))
        self.meta['scramble'] = 'true'
        self.assertTrue(check_metadata(self.meta, self.config, 'train'))

    def test_mismatch(self):
        self.assertTrue(check_metadata(self.meta, dict(self.config, normalize=False), 'test'))
        self.config['channel_stats']['std'] = 1
        self.assertTrue(check_metadata(self.meta, self.config, 'test'))
        self.meta['channel_stats'] = json.dumps(self.config['channel_stats'])
        self.assertTrue(check_metadata(self.meta, self.config, 'test'))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = SCNN().eval()
            checkpoint = root / 'model.pth'
            torch.save(model.state_dict(), checkpoint)
            (root / 'training_config.json').write_text(json.dumps(self.config))
            provenance = dict(model='scnn', split='test', checkpoint=str(checkpoint))
            (root / 'settings.json').write_text(json.dumps(dict(method='saliency', provenance=provenance)))
            source = root / 'rgb.safetensors'
            x = torch.randn(3, 3, 168, 168)
            x[:, :, -1] = 0
            columns = dict(labels=torch.arange(3), num_atoms=torch.full((3,), 167*168))
            save_file(dict(images=x, **columns), source, metadata=self.meta)
            hashes = torch.tensor([list(bytes.fromhex(_image_digest(v))) for v in x], dtype=torch.uint8)
            scores = model(x.requires_grad_())
            targets = scores.argmax(1)
            grad, = torch.autograd.grad(scores.max(1).values.sum(), x)
            data = dict(**columns, file_id=torch.zeros(3, dtype=torch.long), index_in_file=torch.arange(3),
                        image_sha256=hashes, targets=targets, logits=scores.detach(), saliency=grad)
            folder = root / 'saliency_maps'
            folder.mkdir()
            metadata = dict(method='saliency', split='test', tensor_files=[str(source)])
            save_file(data, folder / 'shard_0000.safetensors',
                      metadata={k: json.dumps(v) for k, v in metadata.items()})
            with redirect_stdout(io.StringIO()) as log:
                main(['--root', str(root), '--device', 'cpu'])
            self.assertIn('Sampled preprocessing: MATCH', log.getvalue())
            self.assertIn('Prediction disagreements with saved logits 0', log.getvalue())
            self.assertIn('Max absolute saliency difference 0.0', log.getvalue())

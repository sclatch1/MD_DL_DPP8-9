"""Reproducible whole-atom replacements for saved-image attribution runs."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from src.rgb_distribution import RGBSampler


BASELINE_METHODS = frozenset({'integrated_gradients', 'occlusion'})
HISTOGRAM_DIR = Path(__file__).resolve().parents[2] / 'dataset' / 'rgb_distributions'


def add_baseline_options(parser):
    parser.add_argument('--rgb-histogram', '--occlusion-histogram', type=Path,
                        help='Joint RGB histogram for IG and occlusion (default: model-specific histogram)')
    parser.add_argument('--baseline-seed', '--occlusion-seed', type=int, default=42,
                        help='Base seed for reproducible per-frame RGB draws')


def frame_seed(sample, seed):
    """Keep the same draws when a run is split across jobs."""
    key = f"{seed}:{sample['source_shard']}:{sample['source_index']}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), 'big')


class RGBBaseline:
    def __init__(self, path, seed, model):
        expected = {'SCNN': 'scrambled', 'DCNN': 'unscrambled'}.get(type(model).__name__)
        if path is None:
            if not expected:
                raise ValueError('Specify --rgb-histogram for this model')
            path = HISTOGRAM_DIR / f'{expected}.safetensors'
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'Missing RGB histogram {self.path}. Provide --rgb-histogram.')
        self.seed = seed
        with safe_open(str(self.path), framework='pt') as f:
            metadata = f.metadata() or {}
        if expected and metadata.get('source_xyz') != expected:
            raise ValueError(f'{type(model).__name__} requires a {expected} histogram')
        self.stats = metadata.get('channel_stats')
        # Draw on CPU for identical replacements across CPU and CUDA runs.
        self.sampler = RGBSampler(self.path)

    def baseline(self, sample, device):
        if not sample['normalize'] or sample.get('channel_stats', self.stats) != self.stats:
            raise ValueError('RGB histogram and image normalization must match')
        return self.draw(sample, device)

    def draw(self, sample, device, *, raw_xyz=False):
        generator = torch.Generator().manual_seed(frame_seed(sample, self.seed))
        n = sample['num_atoms']
        pixels = self.sampler.sample(n, generator=generator)
        if raw_xyz:
            # The PDB visualizer packs unstandardized positions into its images.
            stats = json.loads(self.stats)
            pixels = pixels * (torch.tensor(stats['std']) + 1e-6) + torch.tensor(stats['mean'])
        # One triplet per valid atom, in the same row-major order as preprocessing.
        baseline = torch.zeros_like(sample['images'], device='cpu', memory_format=torch.contiguous_format)
        baseline.flatten(2)[0, :, :n] = pixels.T
        return baseline.to(device)
